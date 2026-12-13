// Synthetic encrypted SDUs over a local socketpair. This never opens Bluetooth.
import { dlopen, ptr } from "bun:ffi";
import { AirShieldCipher, AirShieldKeys, AirShieldReceiver } from "../bridge/src/airshield";
import { clockReply, eventLine, nowNs } from "../bridge/src/fastpath-clock";
import { L2capChannel, libc } from "../bridge/src/l2cap";
import { BandSession } from "../bridge/src/session";
import { BandWire, concat } from "../bridge/src/wire";

const socket = dlopen("libc.so.6", { socketpair: { args: ["i32", "i32", "i32", "ptr"], returns: "i32" } });
const fds = new Int32Array(2);
if (socket.symbols.socketpair(1, 5, 0, ptr(fds)) !== 0) throw new Error("socketpair failed");
const key = new Uint8Array(32).fill(42);
const tx = new AirShieldCipher(AirShieldKeys.fixed(key, key), new Uint8Array(16), 1);
const rx = new AirShieldCipher(AirShieldKeys.fixed(key, key), new Uint8Array(16), 1);
const session = new BandSession({});
// Skip only the hardware session handshake; the real authenticated decoder is used below.
Object.assign(session, { receiver: new AirShieldReceiver(rx), setupStage: "input" });
const total = 1200;
let sequence = 0, packet = 0, output = 0, pumping = false;
const writtenAt: number[] = [];
let interval: ReturnType<typeof setInterval>;
const emit = (event: object) => process.stdout.write(eventLine(event));

const channel = new L2capChannel({
  onOpen() { emit({ type: "_fixture_ready" }); },
  onClose(reason) {
    clearInterval(interval);
    libc.symbols.close(fds[1]!);
    if (reason) console.error(reason);
    process.stdin.off("data", onCommand);
    process.stdin.pause();
  },
  onData(bytes, rx = -1) {
    const dispatch = nowNs();
    const earliest = writtenAt[packet];
    if (earliest === undefined || rx < earliest || rx > dispatch) {
      throw new Error("Worker receive time is outside the socket write / dispatch interval");
    }
    const result = session.feed(bytes, performance.now() / 1000, { packet: ++packet, rx, dispatch });
    for (const { payload, timing } of result.events) {
      if (payload.type !== "orientation") continue;
      const event = { type: payload.type, at: Number(payload.timestampUs), values: payload.values };
      process.stdout.write(eventLine(event, timing, ++output, nowNs()));
    }
    if (packet === total) channel.close();
  },
}, true);

function pump() {
  for (let i = 0; i < 4 && sequence < total; i++) {
    const values = new Uint8Array(16);
    const view = new DataView(values.buffer);
    const phase = ++sequence / 50;
    view.setFloat32(0, Math.cos(phase / 2), true);
    view.setFloat32(1 * 4, Math.sin(phase / 2), true);
    const payload = concat(BandWire.field(1, sequence), BandWire.field(2, sequence * 2500), BandWire.field(3, values));
    const encoded = tx.encrypt(BandWire.frame(0x8006, [0x02000212], payload));
    writtenAt.push(nowNs());
    const sent = Number(libc.symbols.write(fds[1]!, ptr(encoded), BigInt(encoded.length)));
    if (sent !== encoded.length) throw new Error("Fixture write failed");
  }
}

let buffer = "";
function onCommand(chunk: Buffer) {
  const lines = (buffer + chunk.toString()).split("\n");
  buffer = lines.pop() ?? "";
  for (const line of lines) {
    const command = line.trim();
    if (command === "replay" && !pumping) {
      pumping = true;
      interval = setInterval(pump, 10);
    } else {
      const reply = clockReply(command);
      if (reply) emit(reply);
    }
    if (command === "stop") channel.close();
  }
}

process.stdin.on("data", onCommand);
process.stdin.on("end", () => channel.close());
channel.adopt(fds[0]!);
