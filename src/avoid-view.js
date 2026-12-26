import { drawStroke } from "./timeline-player.js";

const PREVIEW = { width: 120, height: 80, earlierColor: "#c8c8c8", earlierWidth: 2, strokeWidth: 5 };

// Lists undone AI strokes. Each button switches between avoiding a stroke and
// allowing it again.
export class AvoidView {
  constructor({ section, list, onToggle, onPreview }) {
    this.section = section;
    this.list = list;
    this.onToggle = onToggle;
    this.onPreview = onPreview;
  }

  update(entries, drawing, step) {
    const focusedId = this.list.contains(document.activeElement) ? document.activeElement.dataset.strokeId : null;
    this.section.hidden = entries.length === 0;
    this.list.replaceChildren(...entries.map((entry, index) => this.createItem(entry, index, drawing, step)));
    if (focusedId) this.list.querySelector(`[data-stroke-id="${CSS.escape(focusedId)}"]`)?.focus();
  }

  createItem({ stroke, avoided }, index, drawing, step) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "avoid-item";
    button.dataset.strokeId = stroke.id;
    button.setAttribute("aria-pressed", String(avoided));
    button.setAttribute("aria-label", `Avoid undone AI stroke ${index + 1}`);
    button.title = avoided ? "AI avoids this stroke. Click to allow it again." : "AI may draw this again. Click to avoid it.";

    const label = document.createElement("span");
    label.textContent = avoided ? "Avoiding" : "Allowed";
    button.append(createPreview(drawing.strokes.slice(0, step), stroke), label);

    button.addEventListener("click", () => this.onToggle(stroke.id, !avoided));
    button.addEventListener("pointerenter", () => this.onPreview(stroke));
    button.addEventListener("pointerleave", () => this.onPreview(null));
    button.addEventListener("focus", () => this.onPreview(stroke));
    button.addEventListener("blur", () => this.onPreview(null));
    return button;
  }
}

function createPreview(visibleStrokes, stroke) {
  const canvas = document.createElement("canvas");
  canvas.width = PREVIEW.width;
  canvas.height = PREVIEW.height;
  const ctx = canvas.getContext("2d");
  visibleStrokes.forEach((earlier) => drawStroke(ctx, earlier, { color: PREVIEW.earlierColor, width: PREVIEW.earlierWidth }));
  drawStroke(ctx, stroke, { width: PREVIEW.strokeWidth });
  return canvas;
}
