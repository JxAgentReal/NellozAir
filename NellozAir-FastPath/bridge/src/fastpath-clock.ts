import { dlopen, ptr } from "bun:ffi";

// Bun's hrtime origin can differ between isolates. Read the actual shared
// Linux CLOCK_MONOTONIC directly on both sides of the worker boundary.
const clock = dlopen("libc.so.6", { clock_gettime: { args: ["i32", "ptr"], returns: "i32" } });
const timespec = new BigInt64Array(2);
const clockPointer = ptr(timespec);
export function nowNs() {
  if (clock.symbols.clock_gettime(1, clockPointer) !== 0) throw new Error("CLOCK_MONOTONIC unavailable");
  return Number(timespec[0]) * 1_000_000_000 + Number(timespec[1]);
}

export interface PacketTiming {
  packet: number;
  rx: number;
  dispatch: number;
  decryptStart?: number;
  decryptEnd?: number;
  cryptoNs?: number;
  decoded?: number;
}

export function clockReply(command: string) {
  const received = nowNs();
  const match = /^fastpath-clock ([0-9]{1,14})$/.exec(command);
  return match && { type: "_fastpath_clock", id: Number(match[1]), received, sent: nowNs() };
}

export function eventLine(event: object, timing?: PacketTiming, sequence?: number, bridgeStart?: number) {
  if (!timing) return JSON.stringify(event) + "\n";
  const payloadReady = nowNs();
  const payload = JSON.stringify(event);
  const emit = nowNs();
  const profile = JSON.stringify({ ...timing, event: sequence, bridgeStart, payloadReady, emit });
  return payload.slice(0, -1) + ',"_fastpath":' + profile + "}\n";
}
