import { drawStroke } from "./timeline-player.js";

const STEP_SLOT_WIDTH = 66;
const THUMBNAIL = { width: 120, height: 80, earlierColor: "#c8c8c8", earlierWidth: 2, strokeWidth: 5, eraserColor: "#7f9fc4" };

// Pen strokes need no icon: the thumbnail already shows them.
const STEP_ICON = {
  eraser: "eraser",
  ai: "sparkles",
  robot: "bot"
};

export class TimelineView {
  constructor({ track, icons, range, label, onSeek }) {
    this.track = track;
    this.icons = icons;
    this.range = range;
    this.label = label;
    this.onSeek = onSeek;
    this.drawing = null;
    this.activeIndex = -1;
    this.renderedStrokes = [];
    this.isBound = false;
    this.bindInteractions();
  }

  update(drawing, visibleStep) {
    this.drawing = drawing;
    const total = drawing?.strokes.length ?? 0;
    this.activeIndex = visibleStep > 0 ? Math.min(visibleStep - 1, total - 1) : -1;

    this.range.max = String(Math.max(0, total - 1));
    this.range.value = String(Math.max(0, this.activeIndex));
    this.label.textContent = total === 0 ? "step 0" : `step ${this.activeIndex + 1}/${total}`;

    this.renderSteps();
    this.updateActiveStep();
    this.ensureActiveStepVisible(false);
  }

  renderSteps() {
    const strokes = this.drawing?.strokes ?? [];
    const unchanged = strokes.length === this.renderedStrokes.length
      && strokes.every((stroke, index) => stroke === this.renderedStrokes[index]);
    if (unchanged) return;
    this.renderedStrokes = [...strokes];

    this.icons.innerHTML = "";
    this.icons.style.width = `${Math.max(1, strokes.length) * STEP_SLOT_WIDTH + 28}px`;
    const earlier = createThumbnailCanvas();

    strokes.forEach((stroke, index) => {
      const step = document.createElement("button");
      const iconName = getStepIcon(stroke);

      step.type = "button";
      step.className = `tl-step ${getStepClass(stroke)}`;
      step.title = `Step ${index + 1}: ${stroke.author.type} ${stroke.tool}`;
      step.setAttribute("aria-label", step.title);
      step.dataset.index = String(index);
      step.appendChild(createThumbnail(earlier, stroke));
      if (iconName) {
        step.insertAdjacentHTML("beforeend", `<i data-lucide="${iconName}">${fallbackIcon(iconName)}</i>`);
      }
      step.addEventListener("click", () => this.onSeek(index + 1));
      this.icons.appendChild(step);
    });

    if (window.lucide) window.lucide.createIcons();
  }

  updateActiveStep() {
    this.icons.querySelectorAll(".tl-step").forEach((step) => {
      const index = Number(step.dataset.index);
      step.classList.toggle("active", index === this.activeIndex);
      step.classList.toggle("later", index > this.activeIndex);
      if (index === this.activeIndex) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    });
  }

  ensureActiveStepVisible(center) {
    const active = this.icons.querySelector(`.tl-step[data-index="${this.activeIndex}"]`);
    if (!active) return;

    const centerX = active.offsetLeft + active.offsetWidth / 2;
    const viewLeft = this.track.scrollLeft;
    const viewRight = viewLeft + this.track.clientWidth;
    const padding = STEP_SLOT_WIDTH * 2;
    const isOutside = centerX < viewLeft + padding || centerX > viewRight - padding;
    if (!isOutside && !center) return;

    const target = Math.max(0, centerX - this.track.clientWidth / 2);
    this.track.scrollTo({ left: target, behavior: "auto" });
  }

  bindInteractions() {
    if (this.isBound) return;
    let isScrubbing = false;

    this.track.addEventListener("mousedown", (event) => {
      if (event.button !== 0) return;
      if (event.target.closest(".tl-step")) return;
      isScrubbing = true;
      this.seekNearestStepByClientX(event.clientX);
    });

    window.addEventListener("mousemove", (event) => {
      if (!isScrubbing) return;
      this.seekNearestStepByClientX(event.clientX);
    });

    window.addEventListener("mouseup", () => {
      isScrubbing = false;
    });

    this.track.addEventListener("click", (event) => {
      if (event.target.closest(".tl-step")) return;
      this.seekNearestStepByClientX(event.clientX);
    });

    this.range.addEventListener("input", () => {
      const index = Number(this.range.value) || 0;
      this.onSeek(index + 1);
    });

    this.isBound = true;
  }

  seekNearestStepByClientX(clientX) {
    const strokes = this.drawing?.strokes ?? [];
    if (strokes.length === 0) return;

    const steps = this.icons.querySelectorAll(".tl-step");
    if (steps.length === 0) return;

    const rect = this.track.getBoundingClientRect();
    const localX = clientX - rect.left + this.track.scrollLeft;
    let nearest = 0;
    let minDist = Number.POSITIVE_INFINITY;

    steps.forEach((step, index) => {
      const center = step.offsetLeft + step.offsetWidth / 2;
      const dist = Math.abs(center - localX);
      if (dist < minDist) {
        minDist = dist;
        nearest = index;
      }
    });

    this.onSeek(nearest + 1);
  }
}

function getStepClass(stroke) {
  if (stroke.author?.type === "ai") return "ai";
  if (stroke.tool === "eraser") return "eraser";
  return "brush";
}

function getStepIcon(stroke) {
  if (stroke.author?.type === "ai") return STEP_ICON.ai;
  if (stroke.author?.type === "robot") return STEP_ICON.robot;
  return STEP_ICON[stroke.tool] ?? null;
}

function fallbackIcon(iconName) {
  if (iconName === "eraser") return "E";
  if (iconName === "sparkles") return "AI";
  return "R";
}

function createThumbnailCanvas() {
  const canvas = document.createElement("canvas");
  canvas.width = THUMBNAIL.width;
  canvas.height = THUMBNAIL.height;
  return canvas;
}

// Shows this step's stroke over a faint copy of everything drawn before it,
// then adds the stroke to that faint copy for the next step.
function createThumbnail(earlier, stroke) {
  const canvas = createThumbnailCanvas();
  const ctx = canvas.getContext("2d");
  const isEraser = stroke.tool === "eraser";
  ctx.drawImage(earlier, 0, 0);
  drawStroke(ctx, stroke, {
    color: isEraser ? THUMBNAIL.eraserColor : stroke.style.color,
    width: THUMBNAIL.strokeWidth,
    operation: "source-over"
  });
  drawStroke(earlier.getContext("2d"), stroke, {
    color: THUMBNAIL.earlierColor,
    width: isEraser ? THUMBNAIL.strokeWidth : THUMBNAIL.earlierWidth
  });
  return canvas;
}
