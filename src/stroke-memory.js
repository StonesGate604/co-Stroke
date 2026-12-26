// AI strokes the user has undone. While a stroke is remembered, the AI is asked
// to draw something else. The user can allow any of them again.
export class StrokeMemory {
  constructor() {
    this.entries = [];
  }

  // Human and eraser strokes are not remembered: undoing your own stroke says
  // nothing about what the AI should do.
  remember(drawingId, stroke) {
    if (stroke?.author?.type !== "ai" || stroke.tool !== "pen") return false;
    this.entries = this.entries.filter((entry) => !(entry.drawingId === drawingId && entry.stroke.id === stroke.id));
    this.entries.push({ drawingId, stroke, avoided: true });
    return true;
  }

  // A stroke that is back in the drawing, for example after Restore, is no
  // longer undone. Clearing starts a new drawing with an empty memory.
  list(drawing) {
    const present = new Set(drawing.strokes.map((stroke) => stroke.id));
    return this.entries.filter((entry) => entry.drawingId === drawing.id && !present.has(entry.stroke.id));
  }

  avoided(drawing) {
    return this.list(drawing).filter((entry) => entry.avoided).map((entry) => entry.stroke);
  }

  setAvoided(drawing, strokeId, avoided) {
    const entry = this.list(drawing).find((item) => item.stroke.id === strokeId);
    if (!entry || entry.avoided === avoided) return false;
    entry.avoided = avoided;
    return true;
  }
}

// The part of a stroke an AI service needs in order to avoid it.
export function toAvoidRequest(strokes) {
  return strokes.map(({ id, points }) => ({ id, points: points.map(({ x, y }) => ({ x, y })) }));
}
