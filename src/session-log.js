export const SESSION_LOG_VERSION = "0.1.0";

const SEEK_MERGE_MS = 1000;

// Records what the user and the AI did, in order, for later review. It stays in
// this page and leaves it only inside a file the user exports.
export class SessionLog {
  constructor(now = () => Date.now()) {
    this.now = now;
    this.startedAt = now();
    this.events = [];
  }

  record(type, details = {}) {
    this.events.push({ t: this.now() - this.startedAt, type, ...details });
  }

  // Scrubbing passes through many steps; keep one event with where it ended.
  recordSeek(drawingId, from, to) {
    if (from === to) return;
    const last = this.events[this.events.length - 1];
    const t = this.now() - this.startedAt;
    if (last?.type === "seek" && last.drawingId === drawingId && last.to === from && t - last.t < SEEK_MERGE_MS) {
      last.to = to;
      last.t = t;
      return;
    }
    this.record("seek", { drawingId, from, to });
  }

  toJSON() {
    return {
      version: SESSION_LOG_VERSION,
      startedAt: new Date(this.startedAt).toISOString(),
      events: this.events
    };
  }
}
