export class TimelinePlayer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.drawing = null;
    this.step = 0;
    this.timer = null;
    this.ghosts = [];
    this.onChange = () => {};
    this.clear();
  }

  load(drawing) {
    this.pause();
    this.drawing = drawing;
    this.step = drawing.timeline?.currentStep ?? 0;
    this.render();
    this.emitChange();
  }

  setDrawing(drawing, step = drawing.strokes.length) {
    this.pause();
    this.drawing = drawing;
    this.step = Math.max(0, Math.min(step, drawing.strokes.length));
    this.render();
    this.emitChange();
  }

  play() {
    if (!this.drawing || this.timer) return;
    this.timer = window.setInterval(() => {
      if (this.step >= this.drawing.strokes.length) {
        this.pause();
        return;
      }
      this.step += 1;
      this.render();
      this.emitChange();
    }, 420);
  }

  pause() {
    if (!this.timer) return;
    window.clearInterval(this.timer);
    this.timer = null;
  }

  reset() {
    this.pause();
    this.step = 0;
    this.render();
    this.emitChange();
  }

  seek(step) {
    if (!this.drawing) return;
    this.step = Math.max(0, Math.min(step, this.drawing.strokes.length));
    this.render();
    this.emitChange();
  }

  render(extraStroke = null) {
    this.clear();
    if (!this.drawing) return;
    this.drawing.strokes.slice(0, this.step).forEach((stroke) => this.drawStroke(stroke));
    this.ghosts.forEach((stroke) => drawStroke(this.ctx, stroke, { opacity: 0.45, dash: [2, 10] }));
    if (extraStroke) this.drawStroke(extraStroke);
  }

  // Ghosts are strokes shown for reference that are not part of the drawing.
  showGhosts(strokes) {
    if (!strokes.length && !this.ghosts.length) return;
    this.ghosts = strokes;
    this.render();
  }

  clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.ctx.fillStyle = this.drawing?.canvas?.background ?? "#ffffff";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
  }

  drawStroke(stroke) {
    drawStroke(this.ctx, stroke);
  }

  emitChange() {
    const currentStroke = this.drawing?.strokes[this.step - 1] ?? null;
    this.onChange({
      drawing: this.drawing,
      step: this.step,
      totalSteps: this.drawing?.strokes.length ?? 0,
      currentStroke,
      isPlaying: Boolean(this.timer)
    });
  }
}

export function drawStroke(ctx, stroke, {
  color = stroke.style.color,
  width = stroke.style.width,
  operation = stroke.tool === "eraser" ? "destination-out" : "source-over",
  opacity = stroke.style.opacity ?? 1,
  dash = []
} = {}) {
  const { canvas } = ctx;
  const points = stroke.points;
  if (!points || points.length < 2) return;

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.setLineDash(dash);
  ctx.globalCompositeOperation = operation;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = stroke.style.lineCap ?? "round";
  ctx.lineJoin = stroke.style.lineJoin ?? "round";
  ctx.beginPath();

  const firstPoint = points[0];
  ctx.moveTo(firstPoint.x * canvas.width, firstPoint.y * canvas.height);
  if (points.length === 2) {
    const point = points[1];
    ctx.lineTo(point.x * canvas.width, point.y * canvas.height);
  } else {
    for (let index = 1; index < points.length - 1; index += 1) {
      const point = points[index];
      const nextPoint = points[index + 1];
      const controlX = point.x * canvas.width;
      const controlY = point.y * canvas.height;
      const midpointX = ((point.x + nextPoint.x) / 2) * canvas.width;
      const midpointY = ((point.y + nextPoint.y) / 2) * canvas.height;
      ctx.quadraticCurveTo(controlX, controlY, midpointX, midpointY);
    }

    const lastPoint = points[points.length - 1];
    ctx.lineTo(lastPoint.x * canvas.width, lastPoint.y * canvas.height);
  }
  ctx.stroke();
  ctx.restore();
}
