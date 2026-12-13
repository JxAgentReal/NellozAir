import { readdir } from "node:fs/promises";
import { dirname } from "node:path";
import { BandConnection } from "./src/connection";
import { parseEMGBatch } from "./src/emg";
import { BandIdentity } from "./src/identity";
import { ProtoFields } from "./src/wire";
import { clockReply, eventLine, nowNs } from "./src/fastpath-clock";

const addressPattern = /^[0-9A-F]{2}(?::[0-9A-F]{2}){5}$/;
const args = new Map(process.argv.slice(2).map((arg) => {
  const i = arg.indexOf("=");
  return i === -1 ? [arg, ""] : [arg.slice(0, i), arg.slice(i + 1)];
}));

async function savedAddress(): Promise<string> {
  if (args.has("--address")) return args.get("--address")!.toUpperCase();
  const files = await readdir(dirname(BandIdentity.path("band"))).catch(() => []);
  const addresses = files.map((name) => name.replace(/\.json$/, "").replaceAll("_", ":").toUpperCase())
    .filter((name) => addressPattern.test(name));
  if (addresses.length !== 1) {
    throw new Error("Keine eindeutige Band-Kopplung gefunden. --address angeben oder die vorhandene Kinesis-Kopplung einrichten.");
  }
  return addresses[0]!;
}

const emit = (event: object) => process.stdout.write(eventLine(event));
const studioBluez = process.env.FASTPATH_BLUEZ_STUDIO === "1";
const log = {
  info: (_: string) => {},
  notice: (message: string) => console.error(message),
  error: (message: string) => console.error(message),
};

async function main() {
  const address = await savedAddress();
  if (!addressPattern.test(address)) throw new Error("Ungültige Bluetooth-Adresse.");
  const enrollment = await BandIdentity.enrollment(address);
  if (!enrollment) throw new Error("Für dieses Band ist in WSL keine gespeicherte Kopplung vorhanden.");
  const trace = args.has("--fastpath-trace");
  const connection = new BandConnection(log, trace);
  let eventSequence = 0;
  const wantsEmg = args.has("--emg");
  const wantsWriting = args.has("--writing");
  const seconds = Number(args.get("--seconds") ?? 0);
  const startupSeconds = Number(args.get("--startup-seconds") ?? 105);
  let stopTimer: ReturnType<typeof setTimeout> | undefined;
  let failure: Error | undefined;
  let activeWriting = false;
  let requestedWriting = false;
  let latestSampleAt = -1;
  const stop = () => connection.stop();
  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);
  const expireStartup = () => {
    failure = new Error("Bluetooth-Verbindung hat nicht rechtzeitig geantwortet.");
    stop();
  };
  let deadline = setTimeout(expireStartup, startupSeconds * 1000);
  function extendScan() {
    if (!studioBluez) return;
    clearTimeout(deadline);
    deadline = setTimeout(expireStartup, startupSeconds * 1000);
  }
  let commandBuffer = "";
  const onCommand = (input: Buffer) => {
    commandBuffer += input.toString();
    const commands = commandBuffer.split("\n");
    commandBuffer = (commands.pop() || "").slice(-80);
    for (const command of commands.map((item) => item.trim())) {
      const response = trace ? clockReply(command) : null;
      if (response) {
        emit(response);
        continue;
      }
      if (command === "stop") stop();
      if (command === "restart-motion") connection.restartMotionStreams();
      if (wantsWriting && (command === "writing-on" || command === "writing-off")) {
        requestedWriting = command === "writing-on";
        activeWriting = false;
        latestSampleAt = -1;
        connection.setHandwriting(requestedWriting);
      }
    }
  };
  process.stdin.on("data", onCommand);
  process.stdin.on("end", stop);
  try {
    await new Promise<void>((resolve, reject) => {
      const end = (error?: Error) => failure || error ? reject(failure || error) : resolve();
      connection.start({
        kind: "connect",
        band: { address, addressType: "public", name: args.get("--name") || "" },
        security: "medium", session: { enrollment }, bond: args.has("--pair"),
        directL2cap: args.has("--direct"), psm: 129,
      }, ({ payload, timing }) => {
        try {
          const bridgeStart = timing ? nowNs() : 0;
          const output = timing
            ? (event: object) => process.stdout.write(eventLine(event, timing, ++eventSequence, bridgeStart))
            : emit;
          switch (payload.type) {
            case "preparing":
              extendScan();
              if (studioBluez) output({ type: "studio-searching" });
              if (trace) output({ type: "notice", message: process.env.FASTPATH_CONNECTABLE_SOCKET
                ? "FastPath sucht jetzt ein verbindungsbereites Bandsignal."
                : "FastPath wartet am WSL-Adapter auf ein frisches Bandsignal." });
              break;
            case "connecting":
              extendScan();
              output({ type: "studio-connecting" });
              break;
            case "connected":
              clearTimeout(deadline);
              output({ type: "connected" });
              if (seconds > 0) stopTimer = setTimeout(stop, seconds * 1000);
              if (wantsEmg) connection.setRawEMG(true);
              if (wantsWriting && args.has("--writing-now")) {
                connection.setHandwriting(true);
                requestedWriting = true;
              }
              break;
            case "handedness":
              output({ type: "hand", hand: payload.hand });
              break;
            case "orientation":
            case "gyro":
              output({ type: payload.type, at: Number(payload.timestampUs), values: payload.values });
              break;
            case "gesture": {
              const { finger, action, derivedAction, synthetic, timestampUs, sequence } = payload.gesture;
              output({ type: "gesture", finger, action, derived: derivedAction, synthetic,
                at: Number(timestampUs), sequence: Number(sequence) });
              break;
            }
            case "rawEMGFrame": {
              if (!wantsEmg) break;
              const batch = parseEMGBatch(payload.payload);
              output({ type: "emg", at: Number(batch.timestampUs), sequence: Number(batch.sequence), values: batch.values });
              break;
            }
            case "rawEMGFailure":
              output({ type: "notice", message: payload.message });
              break;
            case "rawEMGState":
              if (studioBluez && payload.enabled) {
                output({ type: "studio-emg-ready" });
              }
              break;
            case "inspection": {
              if (requestedWriting && payload.kind === 0x02000315) {
                const fields = new ProtoFields(payload.payload);
                if ([81n, 82n].includes(fields.integer(1)) && fields.integer(2) !== 1n) {
                  output({ type: "notice", message: "Das Band hat den Handschriftmodus abgelehnt." });
                }
              }
              if (!requestedWriting || payload.kind !== 0x0200020c) break;
              const frame = new ProtoFields(payload.payload);
              const bytes = frame.bytes(3);
              if (bytes.length === 0 || bytes.length % 400 !== 0 || bytes.length > 20000) break;
              const tick = Number(frame.integer(2));
              if (tick && tick === latestSampleAt) break;
              latestSampleAt = tick;
              const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
              const scores = Array.from({ length: bytes.length / 4 }, (_, i) => view.getFloat32(i * 4, true));
              if (!scores.every(Number.isFinite)) break;
              if (!activeWriting) {
                output({ type: "writing_ready", pipeline: Number(frame.integer(10)) });
                activeWriting = true;
              }
              output({ type: "scores", at: tick, scores });
              break;
            }
          }
        } catch (reason) {
          failure = reason instanceof Error ? reason : new Error(String(reason));
          stop();
        }
      }, end).catch(end);
    });
  } finally {
    clearTimeout(deadline);
    clearTimeout(stopTimer);
    process.stdin.off("data", onCommand);
    process.stdin.pause();
    process.off("SIGTERM", stop);
    process.off("SIGINT", stop);
  }
}

await main().catch((error: Error) => {
  emit({ type: "error", message: error.message });
  process.exitCode = 1;
});
