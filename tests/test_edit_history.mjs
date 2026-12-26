import assert from "node:assert/strict";
import test from "node:test";
import { RestorePoints, appendStrokesAtStep, removeVisibleStroke } from "../src/edit-history.js";

const drawingOf = (...ids) => ({ timeline: {}, strokes: ids.map((id) => ({ id })) });
const ids = (drawing) => drawing.strokes.map((stroke) => stroke.id).join("");

test("undo at the end removes the last stroke", () => {
  const result = removeVisibleStroke(drawingOf("A", "B", "C"), 3);
  assert.equal(ids(result.drawing), "AB");
  assert.equal(result.step, 2);
});

test("undo after rewinding removes the visible stroke and keeps later ones", () => {
  const original = drawingOf("A", "B", "C", "D");
  const result = removeVisibleStroke(original, 2);
  assert.equal(ids(result.drawing), "ACD");
  assert.equal(result.step, 1);
  assert.equal(ids(original), "ABCD");
});

test("undo at step 0 does nothing", () => {
  assert.equal(removeVisibleStroke(drawingOf("A"), 0), null);
});

test("editing after a rewind reports how many strokes it replaced", () => {
  const original = drawingOf("A", "B", "C", "D");
  const result = appendStrokesAtStep(original, 2, [{ id: "E" }]);
  assert.equal(ids(result.drawing), "ABE");
  assert.equal(result.step, 3);
  assert.equal(result.replacedCount, 2);
  assert.equal(ids(original), "ABCD");
});

test("restoring replaced strokes keeps the newer version reachable", () => {
  const points = new RestorePoints();
  const original = drawingOf("A", "B", "C", "D");
  const edited = appendStrokesAtStep(original, 2, [{ id: "E" }]);
  points.save(original, 2, "2 later strokes replaced");
  const back = points.restore(edited.drawing, edited.step);
  assert.equal(ids(back.drawing), "ABCD");
  assert.equal(ids(points.restore(back.drawing, back.step).drawing), "ABE");
});

test("repeated undos restore one at a time", () => {
  const points = new RestorePoints();
  let current = { drawing: drawingOf("A", "B", "C"), step: 3 };
  for (let count = 0; count < 2; count += 1) {
    points.save(current.drawing, current.step, "Stroke removed");
    current = removeVisibleStroke(current.drawing, current.step);
  }
  current = points.restore(current.drawing, current.step);
  assert.equal(ids(current.drawing), "AB");
  current = points.restore(current.drawing, current.step);
  assert.equal(ids(current.drawing), "ABC");
  assert.equal(points.latest, null);
});

test("an empty canvas is not worth a restore point", () => {
  const points = new RestorePoints();
  points.save(drawingOf(), 0, "Canvas cleared");
  assert.equal(points.latest, null);
});
