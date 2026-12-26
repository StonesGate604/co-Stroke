import { trimDrawingToStep } from "./stroke-format.js";

const MAX_RESTORE_POINTS = 30;

// Removes only the stroke the user is looking at. Later strokes stay in place.
export function removeVisibleStroke(drawing, step) {
  if (step < 1 || step > drawing.strokes.length) return null;
  const strokes = drawing.strokes.filter((_, index) => index !== step - 1);
  return { drawing: { ...trimDrawingToStep(drawing, step - 1), strokes }, step: step - 1 };
}

export function appendStrokesAtStep(drawing, step, newStrokes) {
  const kept = trimDrawingToStep(drawing, step);
  return {
    drawing: { ...kept, strokes: [...kept.strokes, ...newStrokes] },
    step: step + newStrokes.length,
    replacedCount: Math.max(0, drawing.strokes.length - step)
  };
}

// Keeps versions that an edit would otherwise lose. Drawings are never mutated,
// so a restore point only needs a reference to the earlier version.
export class RestorePoints {
  constructor() {
    this.points = [];
  }

  get latest() {
    return this.points[this.points.length - 1] ?? null;
  }

  save(drawing, step, label) {
    if (!drawing.strokes.length) return;
    this.points.push({ drawing, step, label });
    if (this.points.length > MAX_RESTORE_POINTS) this.points.shift();
  }

  // Swaps in the latest saved version. The current one is saved in turn when it
  // holds strokes the restored version lacks, so restoring never loses work.
  restore(currentDrawing, currentStep) {
    const point = this.points.pop();
    if (!point) return null;
    const restored = new Set(point.drawing.strokes);
    if (currentDrawing.strokes.some((stroke) => !restored.has(stroke))) {
      this.save(currentDrawing, currentStep, "Switch to other version");
    }
    return { drawing: point.drawing, step: point.step };
  }
}
