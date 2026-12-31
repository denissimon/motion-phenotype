"use strict";

// The console page. It holds no model logic: every number comes from the API in app/main.py, 
// and the selected window is sent to POST /predict the way any other client would send it.

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
const SIGNAL_LIMIT = 20; // m/s²: the accelerometer's range in this dataset

const state = {
  model: null,           // GET /model
  userId: null,
  timeline: null,        // GET /subjects/{userId}/timeline
  selectedWindow: 0,
  rawWindow: null,       // GET /subjects/{userId}/windows/{selectedWindow}
  latestRequest: 0,
  timelinePlot: null,    // geometry of the drawn timeline, for the selection marker
  selectionMarker: null,
};

const byId = (id) => document.getElementById(id);
const formatClock = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
const formatPercent = (fraction) => `${(fraction * 100).toFixed(1)} %`;
const axisName = (channel) => channel.split("_").pop(); // acceleration_x → x

async function fetchJson(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return response.json();
}

// Values from the API are data, never markup: they are only ever set as text.
function addElement(parent, tag, text = "", className = "") {
  const child = document.createElement(tag);
  child.textContent = text;
  if (className) child.className = className;
  parent.append(child);
  return child;
}

function addSvg(parent, tag, attributes = {}, text = "") {
  const child = document.createElementNS(SVG_NAMESPACE, tag);
  for (const [name, value] of Object.entries(attributes)) child.setAttribute(name, value);
  child.textContent = text;
  parent.append(child);
  return child;
}

// A vertical hairline that snaps to the nearest position (a window, a sample)
// and a tooltip that reads it out. Both charts use it.
function attachCrosshair(svg, tooltip, plot, positionCount, describe, onSelect) {
  const step = (plot.right - plot.left) / positionCount;
  const crosshair = addSvg(svg, "line", {
    y1: plot.top, y2: plot.bottom, class: "crosshair", visibility: "hidden",
  });
  const hitArea = addSvg(svg, "rect", {
    x: plot.left, y: plot.top, width: plot.right - plot.left,
    height: plot.bottom - plot.top, fill: "transparent",
  });
  const positionAt = (event) => {
    const x = event.clientX - svg.getBoundingClientRect().left;
    return Math.min(positionCount - 1, Math.max(0, Math.floor((x - plot.left) / step)));
  };

  hitArea.addEventListener("pointermove", (event) => {
    const position = positionAt(event);
    const x = plot.left + (position + 0.5) * step;
    crosshair.setAttribute("x1", x);
    crosshair.setAttribute("x2", x);
    crosshair.setAttribute("visibility", "visible");

    const { title, rows } = describe(position);
    tooltip.replaceChildren();
    addElement(tooltip, "div", title, "secondary");
    for (const [value, label] of rows) {
      const row = addElement(tooltip, "div");
      addElement(row, "strong", value);
      addElement(row, "span", label, "label");
    }
    tooltip.hidden = false;
    const fitsOnTheRight = x + 12 + tooltip.offsetWidth <= svg.clientWidth;
    tooltip.style.left = `${fitsOnTheRight ? x + 12 : x - 12 - tooltip.offsetWidth}px`;
  });
  hitArea.addEventListener("pointerleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    tooltip.hidden = true;
  });
  if (onSelect) hitArea.addEventListener("click", (event) => onSelect(positionAt(event)));
}

// One lane per activity, time left to right. Grey band: the true label.
// Blue mark: the prediction. The lane, not a colour, says which activity.
function drawTimeline() {
  if (!state.timeline) return;
  const svg = byId("timeline");
  const {
    predicted_labels: predictedLabels,
    true_labels: trueLabels,
    confidences,
    seconds_per_window: secondsPerWindow,
  } = state.timeline;
  const activities = state.model.activities;
  const laneHeight = 26;
  const plot = { left: 88, right: svg.clientWidth - 8, top: 8 };
  plot.bottom = plot.top + laneHeight * activities.length;
  if (plot.right <= plot.left) return; // no room to draw (a collapsed or hidden window)
  const cellWidth = (plot.right - plot.left) / predictedLabels.length;
  svg.replaceChildren();
  svg.setAttribute("height", plot.bottom + 24);

  activities.forEach((activity, laneIndex) => {
    const laneTop = plot.top + laneIndex * laneHeight;
    const isLastLane = laneIndex === activities.length - 1;
    addSvg(svg, "text", {
      x: plot.left - 10, y: laneTop + laneHeight / 2, class: "lane-name",
      "text-anchor": "end", "dominant-baseline": "central",
    }, activity);
    addSvg(svg, "line", {
      x1: plot.left, x2: plot.right, y1: laneTop + laneHeight, y2: laneTop + laneHeight,
      class: isLastLane ? "axis" : "gridline",
    });
  });

  // One rectangle per run of equal labels, in the lane of that activity.
  const drawRuns = (labels, className, height) => {
    let runStart = 0;
    labels.forEach((label, windowIndex) => {
      if (labels[windowIndex + 1] === label) return; // the run continues
      const laneTop = plot.top + activities.indexOf(label) * laneHeight;
      addSvg(svg, "rect", {
        x: plot.left + runStart * cellWidth, y: laneTop + (laneHeight - height) / 2,
        width: (windowIndex + 1 - runStart) * cellWidth, height, class: className,
      });
      runStart = windowIndex + 1;
    });
  };
  drawRuns(trueLabels, "recorded", 18);
  drawRuns(predictedLabels, "model", 8);

  const recordedSeconds = predictedLabels.length * secondsPerWindow;
  for (let minute = 0; minute * 60 <= recordedSeconds; minute += 5) {
    const x = plot.left + (minute * 60 / secondsPerWindow) * cellWidth;
    addSvg(svg, "line", { x1: x, x2: x, y1: plot.bottom, y2: plot.bottom + 4, class: "axis" });
    addSvg(svg, "text", { x, y: plot.bottom + 17, "text-anchor": "middle" },
      minute === 0 ? "0 min" : String(minute));
  }

  // The selected window: a playhead, so it cannot be mistaken for an axis.
  state.timelinePlot = { left: plot.left, cellWidth };
  state.selectionMarker = addSvg(svg, "path", {
    d: `M-5,0 L5,0 L0,6 Z M0,6 L0,${plot.bottom}`, class: "selection",
  });
  moveSelectionMarker();
  attachCrosshair(svg, byId("timeline-tooltip"), plot, predictedLabels.length, (windowIndex) => ({
    title: formatClock(windowIndex * secondsPerWindow),
    rows: [
      [predictedLabels[windowIndex], `predicted, ${formatPercent(confidences[windowIndex])}`],
      [trueLabels[windowIndex], "true label"],
    ],
  }), selectWindow);
}

function moveSelectionMarker() {
  const x = state.timelinePlot.left + (state.selectedWindow + 0.5) * state.timelinePlot.cellWidth;
  state.selectionMarker.setAttribute("transform", `translate(${x},0)`);
}

function fillActivityTable() {
  const body = byId("activity-table").tBodies[0];
  body.replaceChildren();
  for (const row of state.timeline.activities) {
    const tableRow = addElement(body, "tr");
    addElement(tableRow, "td", row.activity);
    addElement(tableRow, "td", formatClock(row.predicted_s));
    addElement(tableRow, "td", formatClock(row.true_s));
    addElement(tableRow, "td", row.predicted_bouts);
    addElement(tableRow, "td", row.true_bouts);
  }
}

// The table twin of the timeline: every value the chart shows, readable without hovering.
function fillWindowTable() {
  const {
    predicted_labels: predictedLabels,
    true_labels: trueLabels,
    confidences,
    seconds_per_window: secondsPerWindow,
  } = state.timeline;
  const body = byId("window-table").tBodies[0];
  body.replaceChildren();
  predictedLabels.forEach((predictedLabel, windowIndex) => {
    const tableRow = addElement(body, "tr");
    addElement(tableRow, "td", formatClock(windowIndex * secondsPerWindow));
    addElement(tableRow, "td", predictedLabel);
    addElement(tableRow, "td", formatPercent(confidences[windowIndex]));
    addElement(tableRow, "td", trueLabels[windowIndex]);
    addElement(tableRow, "td", predictedLabel === trueLabels[windowIndex] ? "" : "differs");
  });
}

async function selectWindow(windowIndex) {
  const windowCount = state.timeline.predicted_labels.length;
  state.selectedWindow = Math.min(windowCount - 1, Math.max(0, windowIndex));
  moveSelectionMarker();

  // The page is an ordinary client of the API: fetch the raw samples, post them to /predict.
  const request = ++state.latestRequest;
  const rawWindow = await fetchJson(`/subjects/${state.userId}/windows/${state.selectedWindow}`);
  const samples = Object.fromEntries(
    state.model.channels.map((channel) => [channel, rawWindow[channel]]),
  );
  const prediction = await fetchJson("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(samples),
  });
  if (request !== state.latestRequest) return; // a newer selection overtook this one

  state.rawWindow = rawWindow;
  const startSeconds = state.selectedWindow * state.timeline.seconds_per_window;
  const windowSeconds = state.model.window_size / state.model.sample_rate_hz;
  byId("window-summary").textContent =
    `Window ${state.selectedWindow + 1} of ${windowCount} · ` +
    `${formatClock(startSeconds)} to ${formatClock(startSeconds + windowSeconds)} · ` +
    `predicted ${prediction.label}, true ${rawWindow.true_label} · ` +
    `model time ${prediction.latency_ms} ms`;
  drawProbabilities(prediction, rawWindow.true_label);
  drawSignal();
}

// A name, a bar and a figure per class, in the project's fixed class order.
function drawProbabilities(prediction, trueLabel) {
  const container = byId("probabilities");
  container.replaceChildren();
  for (const [activity, probability] of Object.entries(prediction.proba)) {
    const row = addElement(container, "div", "", "probability-row");
    addElement(row, "span", activity);
    const track = addElement(row, "span", "", "track");
    addElement(track, "div", "", "bar").style.width = `${probability * 100}%`;
    addElement(row, "span", formatPercent(probability), "value");
    addElement(row, "span", activity === trueLabel ? "true" : "", "tag");
  }
}

// Three small panels, one per axis, on the same fixed scale so windows compare by eye.
function drawSignal() {
  if (!state.rawWindow) return;
  const svg = byId("signal");
  const channels = state.model.channels;
  const sampleCount = state.model.window_size;
  const sampleRate = state.model.sample_rate_hz;
  const panelHeight = 54;
  const panelGap = 16;
  const plot = { left: 46, right: svg.clientWidth - 8, top: 8 };
  plot.bottom = plot.top + channels.length * panelHeight + (channels.length - 1) * panelGap;
  if (plot.right <= plot.left) return; // no room to draw
  const step = (plot.right - plot.left) / sampleCount;
  svg.replaceChildren();
  svg.setAttribute("height", plot.bottom + 24);

  channels.forEach((channel, panelIndex) => {
    const panelTop = plot.top + panelIndex * (panelHeight + panelGap);
    const yOf = (value) => {
      const clipped = Math.max(-SIGNAL_LIMIT, Math.min(SIGNAL_LIMIT, value));
      return panelTop + (1 - (clipped + SIGNAL_LIMIT) / (2 * SIGNAL_LIMIT)) * panelHeight;
    };
    addSvg(svg, "text", {
      x: 0, y: yOf(0), class: "lane-name", "dominant-baseline": "central",
    }, axisName(channel));
    for (const tick of [SIGNAL_LIMIT, 0, -SIGNAL_LIMIT]) {
      addSvg(svg, "line", {
        x1: plot.left, x2: plot.right, y1: yOf(tick), y2: yOf(tick),
        class: tick === 0 ? "axis" : "gridline",
      });
      addSvg(svg, "text", {
        x: plot.left - 6, y: yOf(tick), "text-anchor": "end", "dominant-baseline": "central",
      }, String(tick).replace("-", "−"));
    }
    const points = state.rawWindow[channel].map((value, sampleIndex) =>
      `${(plot.left + (sampleIndex + 0.5) * step).toFixed(1)},${yOf(value).toFixed(1)}`);
    addSvg(svg, "polyline", { points: points.join(" "), class: "signal" });
  });

  for (let second = 0; second <= sampleCount / sampleRate; second += 2) {
    const x = plot.left + second * sampleRate * step;
    addSvg(svg, "line", { x1: x, x2: x, y1: plot.bottom, y2: plot.bottom + 4, class: "axis" });
    addSvg(svg, "text", { x, y: plot.bottom + 17, "text-anchor": "middle" },
      second === 0 ? "0 s" : String(second));
  }

  attachCrosshair(svg, byId("signal-tooltip"), plot, sampleCount, (sampleIndex) => ({
    title: `${(sampleIndex / sampleRate).toFixed(2)} s`,
    rows: channels.map((channel) => [
      state.rawWindow[channel][sampleIndex].toFixed(2).replace("-", "−"),
      `${axisName(channel)}, m/s²`,
    ]),
  }));
}

async function loadSubject(userId) {
  state.userId = userId;
  state.timeline = await fetchJson(`/subjects/${userId}/timeline`);
  const windowCount = state.timeline.predicted_labels.length;
  byId("subject-summary").textContent =
    `${formatClock(windowCount * state.timeline.seconds_per_window)} recorded · ` +
    `${windowCount} windows · ` +
    `model and label agree on ${formatPercent(state.timeline.accuracy)}`;
  drawTimeline();
  fillActivityTable();
  fillWindowTable();
  await selectWindow(0);
}

async function start() {
  state.model = await fetchJson("/model");
  byId("model-card").textContent =
    `HARTransformer · ${state.model.parameters.toLocaleString("en-US")} parameters · ` +
    `backend ${state.model.model_backend} · version ${state.model.model_version}`;

  const subjects = await fetchJson("/subjects");
  const select = byId("subject");
  for (const subject of subjects) {
    const option = addElement(
      select, "option", `Subject ${subject.user_id} (${formatClock(subject.recorded_s)})`,
    );
    option.value = subject.user_id;
  }
  select.addEventListener("change", () => loadSubject(Number(select.value)));
  byId("timeline").addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    selectWindow(state.selectedWindow + step);
  });
  window.addEventListener("resize", () => {
    drawTimeline();
    drawSignal();
  });
  await loadSubject(subjects[0].user_id);
}

start();
