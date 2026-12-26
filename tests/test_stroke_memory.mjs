import assert from "node:assert/strict";
import test from "node:test";
import { SessionLog } from "../src/session-log.js";
import { StrokeMemory, toAvoidRequest } from "../src/stroke-memory.js";

const ai = (id) => ({ id, author: { type: "ai" }, tool: "pen", points: [{ x: 0.1, y: 0.2, t: 0, p: 0.5 }, { x: 0.3, y: 0.4, t: 40, p: 0.5 }] });
const drawing = (id, ...strokes) => ({ id, strokes });
const ids = (strokes) => strokes.map((stroke) => stroke.id);

test("only undone AI strokes are remembered", () => {
  const memory = new StrokeMemory();
  assert.equal(memory.remember("d1", { ...ai("H"), author: { type: "human" } }), false);
  assert.equal(memory.remember("d1", ai("A")), true);
  assert.deepEqual(ids(memory.avoided(drawing("d1"))), ["A"]);
});

test("a restored stroke is no longer avoided, and is again after another undo", () => {
  const memory = new StrokeMemory();
  memory.remember("d1", ai("A"));
  assert.deepEqual(memory.avoided(drawing("d1", ai("A"))), []);
  memory.remember("d1", ai("A"));
  assert.deepEqual(ids(memory.avoided(drawing("d1"))), ["A"]);
});

test("the user can allow a stroke and avoid it again", () => {
  const memory = new StrokeMemory();
  const current = drawing("d1");
  memory.remember("d1", ai("A"));
  memory.remember("d1", ai("B"));
  assert.equal(memory.setAvoided(current, "A", false), true);
  assert.equal(memory.setAvoided(current, "A", false), false);
  assert.deepEqual(ids(memory.avoided(current)), ["B"]);
  assert.equal(memory.list(current).length, 2);
  memory.setAvoided(current, "A", true);
  assert.deepEqual(ids(memory.avoided(current)), ["A", "B"]);
});

test("a new drawing starts without memory; the earlier one keeps its own", () => {
  const memory = new StrokeMemory();
  memory.remember("d1", ai("A"));
  assert.deepEqual(memory.list(drawing("d2")), []);
  assert.equal(memory.list(drawing("d1")).length, 1);
});

test("an avoid request carries only ids and geometry", () => {
  assert.deepEqual(toAvoidRequest([ai("A")]), [{ id: "A", points: [{ x: 0.1, y: 0.2 }, { x: 0.3, y: 0.4 }] }]);
});

test("the session log keeps order and merges one scrub into one event", () => {
  let time = 1000;
  const log = new SessionLog(() => time);
  log.record("undo", { strokeId: "A" });
  time += 200;
  log.recordSeek("d1", 5, 4);
  time += 100;
  log.recordSeek("d1", 4, 3);
  log.recordSeek("d1", 3, 3);
  time += 5000;
  log.recordSeek("d1", 3, 1);
  assert.deepEqual(log.toJSON().events, [
    { t: 0, type: "undo", strokeId: "A" },
    { t: 300, type: "seek", drawingId: "d1", from: 5, to: 3 },
    { t: 5300, type: "seek", drawingId: "d1", from: 3, to: 1 }
  ]);
});
