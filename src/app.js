import { requestAIContinuation } from "./ai-adapter.js";
import { DrawingInputController } from "./drawing-input.js";
import { resolveModelEndpoint } from "./ai-adapter.js";
import { RestorePoints, appendStrokesAtStep, removeVisibleStroke } from "./edit-history.js";
import { createEmptyDrawing, createStroke, normalizeDrawing, serializeDrawing } from "./stroke-format.js";
import { TimelinePlayer } from "./timeline-player.js";
import { TimelineView } from "./timeline-view.js";

const STROKE_STYLE = {
  humanColor: "#111111",
  aiColor: "#ff44aa",
  width: 4,
  eraserWidth: 10
};

const MAX_CONSECUTIVE_AI_STROKES = 12;

const dom = {
  canvas: document.getElementById("drawingCanvas"),
  loadExampleButton: document.getElementById("loadExampleButton"),
  exportButton: document.getElementById("exportButton"),
  undoButton: document.getElementById("undoButton"),
  clearButton: document.getElementById("clearButton"),
  penToolButton: document.getElementById("penToolButton"),
  eraserToolButton: document.getElementById("eraserToolButton"),
  playButton: document.getElementById("playButton"),
  pauseButton: document.getElementById("pauseButton"),
  resetButton: document.getElementById("resetButton"),
  aiStepButton: document.getElementById("aiStepButton"),
  contextStat: document.getElementById("contextStat"),
  timelineTrack: document.querySelector(".tl-track"),
  timelineIcons: document.getElementById("tl-icons"),
  timelineRange: document.getElementById("timeline"),
  timelineLabel: document.getElementById("tl-label"),
  historyNotice: document.getElementById("historyNotice"),
  restoreButton: document.getElementById("restoreButton"),
  titleStat: document.getElementById("titleStat"),
  categoryStat: document.getElementById("categoryStat"),
  stepStat: document.getElementById("stepStat"),
  authorStat: document.getElementById("authorStat")
};

const state = {
  currentTool: "pen",
  drawing: createCatSession(),
  modelEndpoint: null,
  aiBusy: false,
  revision: 0
};

const restorePoints = new RestorePoints();

const player = new TimelinePlayer(dom.canvas);
const timelineView = new TimelineView({
  track: dom.timelineTrack,
  icons: dom.timelineIcons,
  range: dom.timelineRange,
  label: dom.timelineLabel,
  onSeek: (step) => player.seek(step)
});

player.onChange = ({ drawing, step, totalSteps, currentStroke }) => {
  updateSequenceStats({ drawing, step, totalSteps, currentStroke });
  timelineView.update(drawing, step);
  updateHistoryNotice();
};

new DrawingInputController(dom.canvas, {
  onPreview(points) {
    player.render(buildHumanStroke(points));
  },
  onCommit(points) {
    player.pause();
    addStrokes([buildHumanStroke(points)], player.step);
    setReadyMessage("Stroke added. Keep drawing, or let AI add one.");
  }
});

bindControls();
player.load(state.drawing);
initializeAIConnection();

function initializeAIConnection() {
  try {
    state.modelEndpoint = resolveModelEndpoint();
    setReadyMessage("Draw a stroke to begin, then let AI add one.");
  } catch (error) {
    setContextMessage(error.message, true);
  }
  updateAIButton();
}

function updateAIButton() {
  dom.aiStepButton.disabled = state.aiBusy || !state.modelEndpoint;
}

function setReadyMessage(message) {
  setContextMessage(state.modelEndpoint ? message : "AI is not connected yet. Drawing and replay are available.", !state.modelEndpoint);
}

function applyVersion({ drawing, step }) {
  state.drawing = drawing;
  state.revision += 1;
  player.setDrawing(drawing, step);
}

function addStrokes(strokes, step) {
  const result = appendStrokesAtStep(state.drawing, step, strokes);
  if (result.replacedCount) {
    restorePoints.save(state.drawing, step, `Restore ${countStrokes(result.replacedCount, "replaced stroke")}`);
  }
  applyVersion(result);
}

function restoreVersion() {
  player.pause();
  const restored = restorePoints.restore(state.drawing, player.step);
  if (!restored) return;
  applyVersion({ drawing: restored.drawing, step: restored.drawing.strokes.length });
  setReadyMessage("Version restored. Keep drawing, or let AI add one.");
}

function updateHistoryNotice() {
  const laterStrokes = player.timer ? 0 : state.drawing.strokes.length - player.step;
  const saved = restorePoints.latest;
  dom.historyNotice.textContent = laterStrokes > 0
    ? `Drawing here replaces ${countStrokes(laterStrokes, "later stroke")}`
    : "";
  dom.restoreButton.textContent = saved?.label ?? "";
  dom.restoreButton.hidden = !saved;
}

function countStrokes(count, noun) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

function bindControls() {
  dom.loadExampleButton.addEventListener("click", loadExample);
  dom.exportButton.addEventListener("click", exportDrawing);
  dom.undoButton.addEventListener("click", undoStroke);
  dom.clearButton.addEventListener("click", clearDrawing);
  dom.penToolButton.addEventListener("click", () => selectTool("pen"));
  dom.eraserToolButton.addEventListener("click", () => selectTool("eraser"));
  dom.playButton.addEventListener("click", () => player.play());
  dom.pauseButton.addEventListener("click", () => {
    player.pause();
    updateHistoryNotice();
  });
  dom.resetButton.addEventListener("click", () => player.reset());
  dom.aiStepButton.addEventListener("click", addAIStroke);
  dom.restoreButton.addEventListener("click", restoreVersion);
}

async function loadExample() {
  const response = await fetch(new URL("../data/examples/simple-house.json", import.meta.url));
  const data = await response.json();
  const drawing = normalizeDrawing(data);
  restorePoints.save(state.drawing, player.step, "Restore drawing before load");
  applyVersion({ drawing, step: drawing.strokes.length });
  setReadyMessage("Example loaded. Keep drawing, or let AI add one.");
}

async function addAIStroke() {
  if (state.aiBusy || !state.modelEndpoint) return;
  player.pause();
  updateHistoryNotice();

  if (countTrailingAIStrokes(state.drawing.strokes.slice(0, player.step)) >= MAX_CONSECUTIVE_AI_STROKES) {
    setContextMessage(`AI has drawn ${MAX_CONSECUTIVE_AI_STROKES} strokes in a row. Add one of yours to continue.`, true);
    return;
  }

  state.aiBusy = true;
  updateAIButton();
  setContextMessage("AI is drawing…", false);
  const requestDrawing = state.drawing;
  const requestStep = player.step;
  const requestRevision = state.revision;

  try {
    const response = await requestAIContinuation({
      drawing: requestDrawing,
      currentStep: requestStep,
      options: {
        maxStrokes: 1,
        maxPointsPerStroke: 32,
        steps: 64,
        temperature: 0.55,
        categoryHint: state.drawing.category,
        style: {
          color: STROKE_STYLE.aiColor,
          width: STROKE_STYLE.width
        }
      }
    });

    if (state.drawing !== requestDrawing || state.revision !== requestRevision || player.step !== requestStep) {
      setReadyMessage("The drawing changed while AI was working. Ask it again.");
      return;
    }
    if (!response.strokes.length) {
      setContextMessage("AI had nothing to add. Draw another stroke and ask again.", true);
      return;
    }

    addStrokes(response.strokes, requestStep);
    setContextMessage(`AI added ${countStrokes(response.strokes.length, "stroke")}. Your turn, or ask it again.`);
    setContextDetails(response.context);
  } catch (error) {
    if (state.drawing === requestDrawing && state.revision === requestRevision && player.step === requestStep) {
      setContextMessage(error.message, true);
    }
  } finally {
    state.aiBusy = false;
    updateAIButton();
  }
}

// Technical details stay available on hover for debugging and research sessions.
function setContextDetails(context) {
  if (!context) return;
  const unit = context.unit === "strokes" ? "strokes" : "actions";
  dom.contextStat.title = [
    `Policy: ${context.policy}`,
    `Human: ${context.humanActionsBefore} → ${context.humanActionsUsed} ${unit}`,
    `AI: ${context.aiActionsBefore} → ${context.aiActionsUsed} ${unit}`,
    `Dropped AI strokes: ${context.droppedAIStrokes}`
  ].join("\n");
}

function setContextMessage(message, needsAttention = false) {
  dom.contextStat.textContent = message;
  dom.contextStat.classList.toggle("attention", needsAttention);
  dom.contextStat.removeAttribute("title");
}

function countTrailingAIStrokes(strokes) {
  let count = 0;
  for (let index = strokes.length - 1; index >= 0; index -= 1) {
    if (strokes[index]?.author?.type !== "ai") break;
    count += 1;
  }
  return count;
}

function buildHumanStroke(points) {
  const isEraser = state.currentTool === "eraser";
  return createStroke({
    id: `stroke_${String(state.drawing.strokes.length + 1).padStart(3, "0")}_${Date.now()}`,
    authorType: "human",
    tool: state.currentTool,
    color: isEraser ? "#ffffff" : STROKE_STYLE.humanColor,
    width: isEraser ? STROKE_STYLE.eraserWidth : STROKE_STYLE.width,
    points,
    insertedAtStep: player.step
  });
}

function undoStroke() {
  player.pause();
  updateHistoryNotice();
  const step = player.step;
  const result = removeVisibleStroke(state.drawing, step);
  if (!result) {
    setReadyMessage("No visible stroke to undo.");
    return;
  }
  restorePoints.save(state.drawing, step, "Restore version before undo");
  applyVersion(result);
  setReadyMessage(`Stroke ${step} removed.`);
}

function clearDrawing() {
  player.pause();
  restorePoints.save(state.drawing, player.step, "Restore drawing before clear");
  applyVersion({ drawing: createCatSession(), step: 0 });
  setReadyMessage("Canvas cleared. Draw a stroke to begin.");
}

function createCatSession() {
  return {
    ...createEmptyDrawing(),
    title: "cat-session",
    category: "cat"
  };
}

function exportDrawing() {
  const blob = new Blob([serializeDrawing(state.drawing)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${state.drawing.title || "co-stroke"}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

function selectTool(tool) {
  state.currentTool = tool;
  dom.penToolButton.classList.toggle("selected", tool === "pen");
  dom.eraserToolButton.classList.toggle("selected", tool === "eraser");
}

function updateSequenceStats({ drawing, step, totalSteps, currentStroke }) {
  dom.titleStat.textContent = drawing?.title ?? "none";
  dom.categoryStat.textContent = drawing?.category ?? "none";
  dom.stepStat.textContent = `${step} / ${totalSteps}`;
  dom.authorStat.textContent = currentStroke?.author?.type ?? "none";
}

if (window.lucide) {
  window.lucide.createIcons();
}
