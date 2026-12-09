"use strict";

const el = (id) => document.getElementById(id);
const colors = ["#64dcca", "#f5bb6e", "#aab6ff"];
const phaseNames = { capturing: "Capturing", running: "Running", done: "Result", error: "Error" };
const triggers = { gyro: "Gyro", pc: "PC" };
const number = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });
const fields = ["model", "high", "low", "pre"];
let socket, snapshot, epoch = -1, rows = [], signalRows = [];
let pending, lastResults;

function request(action = "poll", values = {}) {
  if (action !== "poll") {
    pending = { action, values };
  }
}

function connect() {
  socket = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
  function poll() {
    if (socket.readyState !== WebSocket.OPEN) return;
    const message = pending || { action: "poll" };
    pending = undefined;
    socket.send(JSON.stringify({
      after: rows.at(-1)?.[0] ?? -1, epoch, inspect: el("show-window").checked,
      ...message.values, action: message.action,
    }));
  }
  socket.addEventListener("open", poll);
  socket.addEventListener("message", (event) => {
    update(JSON.parse(event.data));
    setTimeout(poll, 50);
  });
  socket.addEventListener("close", () => {
    snapshot = undefined;
    pending = undefined;
    el("connection").textContent = "The connection to the Python server was lost";
    el("connection").classList.remove("online");
    ["start", "apply", "gyro-settings", "expected"].forEach((id) => { el(id).disabled = true; });
    setTimeout(connect, 1500);
  });
}

function syncFields(settings) {
  for (const id of fields) el(id).value = settings[id];
}

// Expected-gesture choices come from the server, so the log and the page use the same names
function syncExpected(data) {
  const select = el("expected");
  if (!select.options.length) {
    for (const name of data.expected_options) {
      const option = add(select, "option", name === "none" ? "(not set)" : name);
      option.value = name;
    }
  }
  if (document.activeElement !== select) select.value = data.expected;
}

function update(data) {
  if (!snapshot) syncFields(data.settings);
  syncExpected(data);
  snapshot = data;
  if (data.epoch !== epoch) {
    epoch = data.epoch;
    rows = [];
  }
  rows.push(...data.samples);
  if (rows.length > 1600) rows = rows.slice(-1600);
  const { info, capture, connected, settings } = data;
  const hardware = info.app_version >= 2;
  const busy = capture && ["capturing", "running"].includes(capture.phase);
  const ok = connected && info.imu_ok;
  el("connection").textContent = connected
    ? [data.port, (info.filter || "–").toUpperCase(), "firmware v" + info.app_version, info.n_classes + " classes"].join(" · ")
    : "UART disconnected · " + data.port;
  el("connection").classList.toggle("online", connected);
  const ready = ok ? "Ready" : connected ? "Waiting for the IMU" : "Waiting for the board";
  el("phase").textContent = capture ? (phaseNames[capture.phase] || ready) : ready;
  const size = capture?.size || info.n_samples || 200;
  el("progress").max = size;
  el("progress").value = capture?.count || 0;
  el("progress-label").textContent = (capture?.count || 0) + " / " + size + " samples";
  el("capture-detail").textContent = capture
    ? [triggers[capture.source], "Trigger #" + capture.trigger, "Window #" + capture.first + "–" + (capture.end - 1)].join(" · ")
    : "";
  const error = data.error || capture?.error || "";
  el("error").hidden = !error;
  el("error").textContent = error;
  el("start").disabled = !ok || !!info.sw1 || !!busy || !!pending;
  el("apply").disabled = !ok || !!busy;
  el("gyro-settings").hidden = !hardware;
  el("gyro-settings").disabled = !ok || !hardware || !!busy;
  el("expected").disabled = !connected;
  el("log-detail").textContent = "Logging to " + data.log.path + " · " + data.log.entries + " captures";
  el("pre").max = size - 3;
  el("hint").textContent = !connected ? "" : info.sw1
    ? hardware ? "SW1 high · Hold the IMU still, then start the movement."
      : "Set SW1 low to use Start on PC."
    : "SW1 low · Press Start on PC, then start the movement.";
  if (ok) {
    const mode = settings.model === "both" ? "CNN + SNN" : settings.model.toUpperCase();
    el("hint").textContent += " · " + mode;
  }
  el("download").hidden = !capture?.exportable;
  el("show-window").disabled = !capture?.count;
  updateResults(capture, data.classes);
  signalRows = rows;
  if (capture?.size && data.window_rows?.length) {
    if (el("show-window").checked) signalRows = data.window_rows;
  }
  const recent = rows.slice(-100);
  const seconds = (recent.at(-1)?.[1] - recent[0]?.[1]) / 1e6;
  const rate = seconds > 0 ? number.format((recent.length - 1) / seconds) + " Hz · " : "";
  el("stream-detail").textContent = rate + "Lost samples " + data.lost;
  el("closed").disabled = !capture?.path?.closed;
  el("path-detail").textContent = capture?.path
    ? (capture.path.corrected ? "Drift-corrected after rest · cm" : "Preliminary estimate · cm") + " · Drag to rotate"
    : capture ? "Waiting for continuous samples for the path." : "Waiting for a capture.";
  draw();
}

function add(parent, tag, content, className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = content;
  parent.append(node);
  return node;
}

function updateResults(capture, classes) {
  const key = JSON.stringify([capture?.results, capture?.dfx]);
  if (key === lastResults) return;
  lastResults = key;
  const root = el("results");
  root.replaceChildren();
  const results = Object.entries(capture?.results || {});
  if (!results.length) add(root, "p", "Waiting for a classification.", "muted");
  for (const [model, result] of results) {
    const card = add(root, "article", "", "result");
    const title = model.toUpperCase() + " · ";
    if (result.status) {
      add(card, "h3", title + result.status_text, "error");
      continue;
    }
    add(card, "h3", title + (classes[result.class_id] ?? "#" + result.class_id), "prediction");
    add(card, "p", "Logits (integer)", "logit-label");
    const max = Math.max(1, ...result.scores.map(Math.abs));
    result.scores.forEach((value, i) => {
      const line = add(card, "div", "", i === result.class_id ? "logit winner" : "logit");
      add(line, "span", classes[i] ?? "#" + i);
      const bar = add(line, "span", "", "bar");
      const fill = add(bar, "i", "");
      fill.style.width = (50 * Math.abs(value) / max) + "%";
      fill.style[value < 0 ? "right" : "left"] = "50%";
      add(line, "strong", String(value));
    });
    const dfx = capture.dfx[model];
    add(card, "p", "Inference " + number.format(result.infer_us / 1000) + " ms"
      + (dfx === undefined ? "" : " · DFX " + number.format(dfx / 1000) + " ms"), "muted timings");
  }
}

function canvasContext(id) {
  const canvas = el(id);
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px system-ui, sans-serif";
  return { ctx, width, height };
}

function line(ctx, x1, y1, x2, y2, color) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function drawSignal(id, raw, filtered, scale) {
  const { ctx, width, height } = canvasContext(id);
  if (!signalRows.length) return;
  const cap = snapshot.capture;
  const first = cap && signalRows.find((r) => r[0] === cap.first);
  const last = cap && (signalRows.find((r) => r[0] === cap.end) || signalRows.find((r) => r[0] === cap.end - 1));
  const inspect = el("show-window").checked && first;
  const rightTime = inspect && last ? last[1] + 150000 : signalRows.at(-1)[1];
  const leftTime = inspect ? first[1] - 150000 : Math.max(0, rightTime - 8000000);
  const visible = signalRows.filter((r) => r[1] >= leftTime && r[1] <= rightTime);
  if (visible.length < 2) return;
  const l = 49, r = width - 12, t = 10, b = height - 23;
  const x = (us) => l + (us - leftTime) / Math.max(1, rightTime - leftTime) * (r - l);
  let max = id === "accel" ? .2 : 5;
  for (const row of visible) {
    for (let i = 0; i < 3; i++) {
      max = Math.max(max, Math.abs(row[raw + i] * scale), Math.abs(row[filtered + i] * scale));
    }
  }
  max *= 1.05;
  const y = (value) => t + (max - value) * (b - t) / (2 * max);
  ctx.fillStyle = "#a7b7cb";
  ctx.textAlign = "right";
  for (const value of [-max, -max / 2, 0, max / 2, max]) {
    line(ctx, l, y(value), r, y(value), value === 0 ? "#536781" : "#28374e");
    ctx.fillText(number.format(value), l - 5, y(value) + 4);
  }
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const us = leftTime + i * (rightTime - leftTime) / 4;
    const tick = x(us);
    line(ctx, tick, t, tick, b, "#28374e");
    ctx.fillText(number.format(us * 1e-6), Math.min(tick, width - 18), b + 16);
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(l, t, r - l, b - t);
  ctx.clip();
  if (first) {
    const end = last?.[1] ?? Math.min(rightTime, visible.at(-1)[1]);
    ctx.fillStyle = "rgba(110, 209, 195, .13)";
    ctx.fillRect(x(first[1]), t, x(end) - x(first[1]), b - t);
  }
  if (cap) {
    const trigger = signalRows.find((row) => row[0] === cap.trigger);
    if (trigger) line(ctx, x(trigger[1]), t, x(trigger[1]), b, "#f58b81");
  }
  for (const offset of [raw, filtered]) {
    const isRaw = offset === raw;
    ctx.setLineDash(isRaw ? [3, 4] : []);
    ctx.globalAlpha = isRaw ? .65 : 1;
    ctx.lineWidth = isRaw ? 1 : 1.6;
    for (let axis = 0; axis < 3; axis++) {
      ctx.strokeStyle = colors[axis];
      ctx.beginPath();
      let prev = -2;
      for (const row of visible) {
        const px = x(row[1]), py = y(row[offset + axis] * scale);
        if (row[0] === prev + 1) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        prev = row[0];
      }
      ctx.stroke();
    }
  }
  ctx.restore();
}

let yaw = -.68, pitch = -.56;
function drawPath() {
  const { ctx, width, height } = canvasContext("path");
  const path = snapshot?.capture?.path;
  const points = (el("closed").checked && path?.closed) || path?.points;
  if (!points?.length) return;
  const center = [], extent = [];
  for (let i = 0; i < 3; i++) {
    const coords = points.map((point) => point[i]);
    const min = Math.min(0, ...coords), max = Math.max(0, ...coords);
    center[i] = (max + min) / 2;
    extent[i] = max - min;
  }
  const scale = Math.min(width, height) * .66 / Math.max(5, ...extent);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  function project(point) {
    const [x, y, z] = point.map((v, i) => v - center[i]);
    return [width / 2 + scale * (x * cy - y * sy),
      height / 2 - scale * (sp * (x * sy + y * cy) + cp * z)];
  }
  const origin = project([0, 0, 0]);
  const axisLength = Math.max(2, ...extent) * .32;
  for (let i = 0; i < 3; i++) {
    const axis = [0, 0, 0];
    axis[i] = axisLength;
    const end = project(axis);
    line(ctx, ...origin, ...end, colors[i]);
    ctx.fillStyle = colors[i];
    ctx.fillText("XYZ"[i], end[0] + 3, end[1] - 3);
  }
  ctx.strokeStyle = "#f3f6fd";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(...project(points[0]));
  for (const point of points.slice(1)) ctx.lineTo(...project(point));
  ctx.stroke();
  for (const [point, color] of [[points[0], colors[0]], [points.at(-1), "#f58b81"]]) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(...project(point), 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function draw() {
  if (!snapshot) return;
  if (!el("show-window").checked) signalRows = rows;
  drawSignal("accel", 2, 8, snapshot.imu.accel_mg_per_lsb / 1000);
  drawSignal("gyro", 5, 11, snapshot.imu.gyro_mdps_per_lsb / 1000);
  drawPath();
}

el("start").addEventListener("click", () => {
  request("start");
  el("start").disabled = true;
});
el("settings").addEventListener("submit", (event) => {
  event.preventDefault();
  const [high, low, pre] = fields.slice(1).map((id) => el(id).valueAsNumber);
  request("settings", { model: el("model").value, high, low, pre });
});
el("expected").addEventListener("change", () => request("expected", { expected: el("expected").value }));
el("closed").addEventListener("change", drawPath);
el("show-window").addEventListener("change", () => {
  signalRows = (el("show-window").checked && snapshot?.window_rows?.length) ? snapshot.window_rows : rows;
  draw();
});
el("path").addEventListener("pointerdown", (event) => el("path").setPointerCapture(event.pointerId));
el("path").addEventListener("pointermove", (event) => {
  if (!el("path").hasPointerCapture(event.pointerId)) return;
  yaw += event.movementX * .012;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + event.movementY * .012));
  drawPath();
});
new ResizeObserver(draw).observe(el("accel"));
new ResizeObserver(drawPath).observe(el("path"));
connect();
