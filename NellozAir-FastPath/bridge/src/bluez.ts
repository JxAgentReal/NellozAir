// BlueZ over D-Bus through busctl: discovery, GATT reads, pairing, and battery.
// No native D-Bus library is needed; busctl ships with systemd on every BlueZ system.
// Replies are parsed from busctl's typed text output (see dbus-text.ts).

import { $ } from "bun";
import { type PropertyMap, asMap, getBoolean, getNumber, getString, getStrings, parseReply } from "./dbus-text";
import type { BandDevice } from "./gestures";

export const BAND_SERVICE = "0000feb8-0000-1000-8000-00805f9b34fb";
export const PSM_CHARACTERISTIC = "2d41da7c-82b6-42aa-b34e-e2e01df8cc1a";
export const BATTERY_SERVICE = "0000180f-0000-1000-8000-00805f9b34fb";
export const BATTERY_LEVEL = "00002a19-0000-1000-8000-00805f9b34fb";

export class BluezError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BluezError";
  }
}

/// path -> interface -> properties
export type Objects = Map<string, Map<string, PropertyMap>>;

async function busctl(args: string[], timeoutSeconds = 30): Promise<string> {
  const result = await $`busctl --timeout=${timeoutSeconds} ${args}`.quiet().nothrow();
  if (result.exitCode !== 0) {
    const message = result.stderr.toString().trim() || result.stdout.toString().trim() || `busctl exited ${result.exitCode}`;
    throw new BluezError(message.replace(/^Call failed: /, ""));
  }
  return result.stdout.toString();
}

export async function objects(): Promise<Objects> {
  const raw = await busctl(["call", "org.bluez", "/", "org.freedesktop.DBus.ObjectManager", "GetManagedObjects"]);
  const [tree] = parseReply(raw);
  const out: Objects = new Map();
  for (const [path, ifaces] of asMap(tree)) {
    const byInterface = new Map<string, PropertyMap>();
    for (const [name, props] of asMap(ifaces)) byInterface.set(String(name), asMap(props));
    out.set(String(path), byInterface);
  }
  return out;
}

export function devicePath(adapter: string, address: string): string {
  return `${adapter}/dev_${address.replace(/:/g, "_")}`;
}

export async function adapterPath(): Promise<string> {
  const all = await objects();
  for (const [path, ifaces] of all) {
    const adapter = ifaces.get("org.bluez.Adapter1");
    if (!adapter) continue;
    if (getBoolean(adapter, "Powered") !== true) throw new BluezError("Bluetooth is turned off. Turn it on to connect your band.");
    return path;
  }
  throw new BluezError("No Bluetooth adapter found. Is bluetoothd running?");
}

function deviceFrom(props: PropertyMap): BandDevice | undefined {
  const address = getString(props, "Address");
  if (!address) return undefined;
  const name = getString(props, "Name") ?? getString(props, "Alias") ?? "";
  const rssi = getNumber(props, "RSSI");
  return {
    address,
    addressType: getString(props, "AddressType") === "random" ? "random" : "public",
    name,
    ...(rssi !== undefined ? { rssi } : {}),
  };
}

export function isBandName(name: string): boolean {
  return name.toLowerCase().startsWith("meta band");
}

// BlueZ ties a discovery session to the D-Bus client that started it. `busctl call StartDiscovery`
// exits as soon as the reply arrives, so BlueZ drops that session at once and nothing is scanned.
// Hold the session with a long-lived bluetoothctl process for as long as we need to discover.
let discoverySession: ReturnType<typeof Bun.spawn> | undefined;

export function holdDiscovery(maxSeconds = 600): void {
  if (discoverySession && discoverySession.exitCode === null) return;
  discoverySession = Bun.spawn(["bluetoothctl", "--timeout", String(maxSeconds), "scan", "on"], {
    stdin: "ignore", stdout: "ignore", stderr: "ignore",
  });
}

export async function releaseDiscovery(): Promise<void> {
  const proc = discoverySession;
  discoverySession = undefined;
  if (!proc || proc.exitCode !== null) return;
  proc.kill();
  await proc.exited.catch(() => {});
}

/// Scan for advertising bands. Already-known bands are listed even if quiet, without an RSSI.
export async function scan(seconds: number, onProgress?: (found: BandDevice[]) => void): Promise<BandDevice[]> {
  const adapter = await adapterPath();
  holdDiscovery(seconds + 5);
  const found = new Map<string, BandDevice>();
  const deadline = Date.now() + seconds * 1000;
  try {
    while (Date.now() < deadline) {
      for (const [path, ifaces] of await objects()) {
        if (!path.startsWith(adapter + "/dev_")) continue;
        const props = ifaces.get("org.bluez.Device1");
        const device = props && deviceFrom(props);
        if (device && isBandName(device.name)) found.set(device.address, device);
      }
      onProgress?.([...found.values()]);
      await Bun.sleep(1000);
    }
  } finally {
    await releaseDiscovery();
  }
  return [...found.values()].sort((a, b) => (b.rssi ?? -127) - (a.rssi ?? -127));
}

// Use BlueZ's live advertising notifications. A cached RSSI is neither
// proof of presence nor proof that an identical fresh reading is stale.
let freshDiscovery: ReturnType<typeof Bun.spawn> | undefined;

export async function discoverBand(saved: BandDevice, seconds: number, requireBond = true,
  onReady?: () => void, connectDuringScan?: (event: "connecting" | "retry") => void):
  Promise<{ path: string; device: BandDevice } | undefined> {
  const adapter = await adapterPath();
  const helper = new URL("./fresh-advertisement.py", import.meta.url).pathname;
  const proc = Bun.spawn(["/usr/bin/python3", decodeURIComponent(helper), adapter, saved.address, saved.name,
    String(seconds), connectDuringScan ? "connect" : requireBond ? "existing" : "pair"], {
    stdin: "ignore", stdout: "pipe", stderr: "pipe",
  });
  freshDiscovery = proc;
  try {
    const read = async () => {
      let buffer = "";
      let found: { path: string; device: BandDevice } | undefined;
      const decoder = new TextDecoder();
      for await (const chunk of proc.stdout) {
        const lines = (buffer + decoder.decode(chunk, { stream: true })).split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line) continue;
          const item = JSON.parse(line);
          if (item.ready === true) onReady?.();
          else if (item.connecting === true) connectDuringScan?.("connecting");
          else if (typeof item.retry === "string") connectDuringScan?.("retry");
          else found = item;
        }
      }
      return found;
    };
    const [output, error, status] = await Promise.all([read(), new Response(proc.stderr).text(), proc.exited]);
    if (freshDiscovery !== proc) return undefined;
    if (status !== 0) throw new BluezError("Live BLE discovery failed: " + error.trim().split("\n").at(-1));
    return output;
  } finally {
    if (freshDiscovery === proc) freshDiscovery = undefined;
  }
}

export async function isDiscovering(): Promise<boolean> {
  const adapter = await adapterPath();
  const props = (await objects()).get(adapter)?.get("org.bluez.Adapter1");
  return props ? getBoolean(props, "Discovering") === true : false;
}

/// Ends our own discovery session. Sessions held by other clients are left alone.
export async function stopDiscovery(): Promise<void> {
  const proc = freshDiscovery;
  freshDiscovery = undefined;
  if (proc && proc.exitCode === null) {
    proc.kill();
    await proc.exited.catch(() => {});
  }
  await releaseDiscovery();
}

export async function knownDevice(address: string): Promise<BandDevice | undefined> {
  const adapter = await adapterPath();
  const props = (await objects()).get(devicePath(adapter, address))?.get("org.bluez.Device1");
  return props ? deviceFrom(props) : undefined;
}

export async function deviceByPath(path: string): Promise<BandDevice | undefined> {
  const props = (await objects()).get(path)?.get("org.bluez.Device1");
  return props ? deviceFrom(props) : undefined;
}

/// The currently-connected Meta Band object. After pairing, BlueZ may move the device from the
/// advertised random-address path to its identity path, so callers must re-resolve by connection.
export async function connectedBand(saved?: BandDevice): Promise<{ path: string; device: BandDevice } | undefined> {
  for (const [path, ifaces] of await objects()) {
    const props = ifaces.get("org.bluez.Device1");
    if (!props || getBoolean(props, "Connected") !== true) continue;
    const device = deviceFrom(props);
    if (device && isBandName(device.name) && (!saved || device.address.toUpperCase() === saved.address.toUpperCase()
      || (saved.name && device.name.toUpperCase() === saved.name.toUpperCase()))) return { path, device };
  }
  return undefined;
}

/// Finds the saved band in BlueZ's cache. The band advertises with a rotating private address;
/// once BlueZ bonds with it the Device1 Address becomes the identity address while the object
/// path may keep the old one, so match by address, then path, then unique name.
export async function findDevice(saved: BandDevice): Promise<{ path: string; device: BandDevice } | undefined> {
  const adapter = await adapterPath();
  const candidates: { path: string; device: BandDevice }[] = [];
  for (const [path, ifaces] of await objects()) {
    if (!path.startsWith(adapter + "/dev_")) continue;
    const props = ifaces.get("org.bluez.Device1");
    const device = props && deviceFrom(props);
    if (device) candidates.push({ path, device });
  }
  const byAddress = candidates.find((c) => c.device.address.toUpperCase() === saved.address.toUpperCase());
  if (byAddress) return byAddress;
  const byPath = candidates.find((c) => c.path === devicePath(adapter, saved.address));
  if (byPath) return byPath;
  const byName = candidates.filter((c) => saved.name && c.device.name === saved.name);
  return byName.length === 1 ? byName[0] : undefined;
}

async function property(path: string, iface: string, name: string): Promise<unknown> {
  const raw = await busctl(["get-property", "org.bluez", path, iface, name], 10);
  return parseReply(raw)[0];
}

export interface DeviceState {
  connected: boolean;
  paired: boolean;
  bonded: boolean;
  trusted: boolean;
  servicesResolved: boolean;
}

export async function deviceState(path: string): Promise<DeviceState> {
  const props = (await objects()).get(path)?.get("org.bluez.Device1");
  if (!props) throw new BluezError("This band isn't known to BlueZ yet. Run a scan with it in pairing mode.");
  return {
    connected: getBoolean(props, "Connected") === true,
    paired: getBoolean(props, "Paired") === true,
    bonded: getBoolean(props, "Bonded") === true,
    trusted: getBoolean(props, "Trusted") === true,
    servicesResolved: getBoolean(props, "ServicesResolved") === true,
  };
}

/// Connect the LE link through BlueZ so GATT is available and the L2CAP socket can share the ACL.
export async function connect(path: string, timeoutSeconds = 18): Promise<void> {
  const deadline = Date.now() + timeoutSeconds * 1000;
  if (!(await deviceState(path)).connected) {
    try {
      if (process.env.FASTPATH_V1_HANDOFF === "1") {
        const helper = decodeURIComponent(new URL("./bonded-connect.py", import.meta.url).pathname);
        const result = await $`/usr/bin/python3 ${helper} ${path} ${String(timeoutSeconds)}`.quiet().nothrow();
        if (result.exitCode !== 0) throw new BluezError(result.stderr.toString().trim());
      } else {
        await busctl(["call", "org.bluez", path, "org.bluez.Device1", "Connect"], timeoutSeconds);
      }
    } catch (error) {
      if (!(error instanceof BluezError) || !/InProgress|AlreadyConnected|already connected/i.test(error.message)) throw error;
    }
  }
  while (Date.now() < deadline) {
    if ((await property(path, "org.bluez.Device1", "ServicesResolved")) === true) return;
    await Bun.sleep(250);
  }
  throw new BluezError("The band connected but its services never resolved.");
}

export async function disconnect(path: string, timeoutSeconds = 15): Promise<void> {
  await busctl(["call", "org.bluez", path, "org.bluez.Device1", "Disconnect"], timeoutSeconds).catch(() => {});
}

export async function pair(path: string): Promise<void> {
  const state = await deviceState(path);
  if (!state.paired) {
    try {
      await busctl(["call", "org.bluez", path, "org.bluez.Device1", "Pair"], 90);
    } catch (error) {
      if (!(error instanceof BluezError && /AlreadyExists/.test(error.message))) throw error;
    }
  }
  await busctl(["set-property", "org.bluez", path, "org.bluez.Device1", "Trusted", "b", "true"], 10);
}

export async function removeDevice(address: string): Promise<void> {
  const adapter = await adapterPath();
  await busctl(["call", "org.bluez", adapter, "org.bluez.Adapter1", "RemoveDevice", "o", devicePath(adapter, address)], 15);
}

export async function removeDeviceByPath(adapter: string, path: string): Promise<void> {
  await busctl(["call", "org.bluez", adapter, "org.bluez.Adapter1", "RemoveDevice", "o", path], 15);
}

export async function characteristicPath(device: string, uuid: string): Promise<string | undefined> {
  for (const [path, ifaces] of await objects()) {
    if (!path.startsWith(device + "/")) continue;
    const props = ifaces.get("org.bluez.GattCharacteristic1");
    if (props && getString(props, "UUID")?.toLowerCase() === uuid) return path;
  }
  return undefined;
}

export async function hasService(device: string, uuid: string): Promise<boolean> {
  const props = (await objects()).get(device)?.get("org.bluez.Device1");
  return props ? getStrings(props, "UUIDs").map((u) => u.toLowerCase()).includes(uuid) : false;
}

export async function readCharacteristic(path: string): Promise<Uint8Array> {
  const raw = await busctl(["call", "org.bluez", path, "org.bluez.GattCharacteristic1", "ReadValue", "a{sv}", "0"], 15);
  const [value] = parseReply(raw);
  if (!(value instanceof Uint8Array)) throw new BluezError("Unexpected characteristic value format");
  return value;
}

/// Battery percent from BlueZ's Battery1 interface, falling back to the GATT level characteristic.
export async function batteryPercent(device: string): Promise<number | undefined> {
  const percent = await property(device, "org.bluez.Battery1", "Percentage").catch(() => undefined);
  if (typeof percent === "number" && percent >= 0 && percent <= 100) return percent;
  const path = await characteristicPath(device, BATTERY_LEVEL);
  if (!path) return undefined;
  const value = await readCharacteristic(path).catch(() => undefined);
  return value && value.length === 1 && value[0]! <= 100 ? value[0] : undefined;
}
