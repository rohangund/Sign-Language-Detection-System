const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const stageEmpty = document.getElementById("stageEmpty");
const startCamBtn = document.getElementById("startCamBtn");
const toggleCamBtn = document.getElementById("toggleCamBtn");
const modeSelect = document.getElementById("modeSelect");
const connPill = document.getElementById("connPill");
const fpsVal = document.getElementById("fpsVal");
const latVal = document.getElementById("latVal");
const handsVal = document.getElementById("handsVal");
const kindBadge = document.getElementById("kindBadge");
const predLabel = document.getElementById("predLabel");
const confBar = document.getElementById("confBar");
const confText = document.getElementById("confText");
const holdBar = document.getElementById("holdBar");
const holdText = document.getElementById("holdText");
const energyText = document.getElementById("energyText");
const energySpark = document.getElementById("energySpark");
const sparkCtx = energySpark.getContext("2d");
const transcriptBox = document.getElementById("transcriptBox");
const historyList = document.getElementById("historyList");
const eventCount = document.getElementById("eventCount");
const autoSpeakToggle = document.getElementById("autoSpeakToggle");
const voiceSelect = document.getElementById("voiceSelect");

const captureCanvas = document.createElement("canvas");
captureCanvas.width = 480;
captureCanvas.height = 270;
const captureCtx = captureCanvas.getContext("2d");

let stream = null;
let ws = null;
let running = false;
let inFlight = false;
let lastFrameAt = performance.now();
let fpsSmooth = 0;
let tokens = [];
let events = [];
let energyHistory = [];

let recording = false;
let recLabel = "";
let recFrames = [];
let recWrists = [];
const REC_TARGET = 24;

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "library") loadCatalog();
    if (btn.dataset.tab === "trainer") loadTrainerState();
    if (btn.dataset.tab === "analytics") loadAnalytics();
  });
});

function loadVoices() {
  if (!("speechSynthesis" in window)) return;
  const voices = speechSynthesis.getVoices();
  voiceSelect.innerHTML = "";
  voices.forEach((v, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${v.name} (${v.lang})`;
    voiceSelect.appendChild(opt);
  });
}

if ("speechSynthesis" in window) {
  loadVoices();
  speechSynthesis.onvoiceschanged = loadVoices;
}

function speakText(text) {
  if (!text || !("speechSynthesis" in window)) return;
  const utt = new SpeechSynthesisUtterance(text);
  const voices = speechSynthesis.getVoices();
  const idx = parseInt(voiceSelect.value, 10);
  if (!Number.isNaN(idx) && voices[idx]) utt.voice = voices[idx];
  speechSynthesis.speak(utt);
}

function formatTranscript() {
  let out = "";
  for (const tok of tokens) {
    if (tok === " ") {
      if (out && !out.endsWith(" ")) out += " ";
    } else if (tok.length === 1) {
      out += tok;
    } else {
      if (out && !out.endsWith(" ")) out += " ";
      out += tok + " ";
    }
  }
  return out.trim();
}

function renderTranscript() {
  const txt = formatTranscript();
  transcriptBox.innerHTML = txt
    ? txt
    : '<span class="placeholder">Hold a gesture or perform a motion sign to build text…</span>';
}

function addCommitted(label, kind, conf) {
  tokens.push(label);
  renderTranscript();
  events.unshift({ label, kind, conf, time: new Date().toLocaleTimeString() });
  if (events.length > 25) events.pop();
  eventCount.textContent = String(events.length);
  historyList.innerHTML = events
    .map(
      (e) =>
        `<li><span><strong>${e.label}</strong> <span class="muted">${e.kind}</span></span><span class="muted">${Math.round(e.conf * 100)}%</span></li>`
    )
    .join("");
  if (autoSpeakToggle.checked) speakText(label);
}

function drawHands(hands) {
  overlay.width = video.videoWidth || 1280;
  overlay.height = video.videoHeight || 720;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!hands || !hands.length) return;

  for (const hand of hands) {
    const pts = hand.landmarks.map(([x, y]) => [x * overlay.width, y * overlay.height]);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
    }
    ctx.stroke();

    for (let i = 0; i < pts.length; i++) {
      const tip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      ctx.fillStyle = tip ? "#f59e0b" : "#f8fafc";
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], tip ? 5.5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function drawSparkline(val) {
  energyHistory.push(val);
  if (energyHistory.length > 48) energyHistory.shift();
  const w = energySpark.width;
  const h = energySpark.height;
  sparkCtx.clearRect(0, 0, w, h);
  sparkCtx.strokeStyle = "#6366f1";
  sparkCtx.lineWidth = 2;
  sparkCtx.beginPath();
  const maxVal = Math.max(0.06, ...energyHistory);
  energyHistory.forEach((v, i) => {
    const x = (i / Math.max(1, energyHistory.length - 1)) * w;
    const y = h - Math.min(1, v / maxVal) * (h - 4) - 2;
    if (i === 0) sparkCtx.moveTo(x, y);
    else sparkCtx.lineTo(x, y);
  });
  sparkCtx.stroke();
}

function sendFrame() {
  if (!running || !ws || ws.readyState !== WebSocket.OPEN || inFlight) return;
  if (video.readyState < 2) {
    requestAnimationFrame(sendFrame);
    return;
  }
  inFlight = true;
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  captureCanvas.toBlob(
    (blob) => {
      if (blob && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(blob);
      } else {
        inFlight = false;
      }
    },
    "image/jpeg",
    0.72
  );
}

function handleMessage(ev) {
  inFlight = false;
  const data = JSON.parse(ev.data);
  const now = performance.now();
  const dt = (now - lastFrameAt) / 1000;
  lastFrameAt = now;
  if (dt > 0) fpsSmooth = 0.8 * fpsSmooth + 0.2 * (1 / dt);

  fpsVal.textContent = fpsSmooth.toFixed(1);
  latVal.textContent = String(Math.round(data.latency_ms));
  handsVal.textContent = String(data.hand_count);

  const label = data.stable_label || data.label || "—";
  predLabel.textContent = label;
  kindBadge.textContent = data.kind === "none" ? "IDLE" : data.kind;
  kindBadge.className = `kind-badge ${data.kind}`;

  const confPct = Math.round((data.confidence || 0) * 100);
  confBar.style.width = `${confPct}%`;
  confText.textContent = `${confPct}%`;

  const holdPct = Math.round((data.hold_progress || 0) * 100);
  holdBar.style.width = `${holdPct}%`;
  holdText.textContent = `${holdPct}%`;

  energyText.textContent = (data.motion_energy || 0).toFixed(3);
  drawSparkline(data.motion_energy || 0);
  drawHands(data.hands);

  if (data.committed) {
    addCommitted(data.committed, data.kind, data.confidence || 0);
  }

  if (recording && data.norm_frame && data.wrist) {
    recFrames.push(data.norm_frame);
    recWrists.push(data.wrist);
    const pct = Math.min(100, Math.round((recFrames.length / REC_TARGET) * 100));
    document.getElementById("recBar").style.width = `${pct}%`;
    document.getElementById("recStatus").textContent = `Recording ${recFrames.length}/${REC_TARGET}`;
    if (recFrames.length >= REC_TARGET) {
      finishRecording();
    }
  }

  if (running) requestAnimationFrame(sendFrame);
}

async function startCamera() {
  if (running) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    video.srcObject = stream;
    stageEmpty.classList.add("hidden");
    toggleCamBtn.textContent = "Stop";

    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
    ws.onopen = () => {
      connPill.textContent = "Live";
      connPill.classList.add("online");
      running = true;
      ws.send(JSON.stringify({ type: "mode", mode: modeSelect.value }));
      sendFrame();
    };
    ws.onmessage = handleMessage;
    ws.onclose = () => {
      connPill.textContent = "Offline";
      connPill.classList.remove("online");
      running = false;
    };
  } catch (err) {
    alert(`Could not access webcam: ${err.message}`);
  }
}

function stopCamera() {
  running = false;
  inFlight = false;
  if (ws) {
    ws.close();
    ws = null;
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  stageEmpty.classList.remove("hidden");
  toggleCamBtn.textContent = "Start";
}

startCamBtn.addEventListener("click", startCamera);
toggleCamBtn.addEventListener("click", () => (running ? stopCamera() : startCamera()));
modeSelect.addEventListener("change", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "mode", mode: modeSelect.value }));
  }
});

document.getElementById("undoBtn").addEventListener("click", () => {
  tokens.pop();
  renderTranscript();
});
document.getElementById("spaceBtn").addEventListener("click", () => {
  if (tokens.length && tokens[tokens.length - 1] !== " ") tokens.push(" ");
  renderTranscript();
});
document.getElementById("clearBtn").addEventListener("click", () => {
  tokens = [];
  renderTranscript();
});
document.getElementById("speakBtn").addEventListener("click", () => speakText(formatTranscript()));
document.getElementById("copyBtn").addEventListener("click", async () => {
  const txt = formatTranscript();
  if (txt) await navigator.clipboard.writeText(txt);
});
document.getElementById("exportBtn").addEventListener("click", () => {
  const txt = formatTranscript();
  if (!txt) return;
  const blob = new Blob([txt], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "signbridge-transcript.txt";
  a.click();
});

async function loadCatalog() {
  const res = await fetch("/api/gestures");
  const data = await res.json();
  const dyn = data.dynamic || [];
  const two = data.static?.two_hand || [];
  const single = data.static?.single_hand || [];
  const ml = data.custom_ml || [];

  document.getElementById("catalogSummary").textContent =
    `${dyn.length} dynamic + ${two.length} two-hand + ${single.length} single-hand + ${ml.length} custom ML`;
  document.getElementById("dynamicChips").innerHTML = dyn.map((g) => `<span class="chip dynamic">${g}</span>`).join("");
  document.getElementById("twoHandChips").innerHTML = two.map((g) => `<span class="chip two-hand">${g}</span>`).join("");
  document.getElementById("singleHandChips").innerHTML = single.map((g) => `<span class="chip single">${g}</span>`).join("");
  document.getElementById("mlChips").innerHTML = ml.length
    ? ml.map((g) => `<span class="chip">${g}</span>`).join("")
    : '<span class="muted">No custom model trained yet.</span>';
}

async function loadTrainerState() {
  const [dsRes, mRes] = await Promise.all([fetch("/api/dataset"), fetch("/api/model/metrics")]);
  const ds = await dsRes.json();
  const entries = Object.entries(ds.counts || {});
  document.getElementById("datasetList").innerHTML = entries.length
    ? `<strong>Recorded Sequences (${ds.total}):</strong> ` + entries.map(([k, v]) => `${k}: ${v}`).join(" | ")
    : "No sequences recorded yet.";

  const mData = await mRes.json();
  if (mData.ready && mData.metrics) {
    renderMetrics(mData.metrics);
  }
}

function renderMetrics(m) {
  const cvText = m.cv_accuracy !== null ? `${(m.cv_accuracy * 100).toFixed(1)}% (+/- ${(m.cv_std * 100).toFixed(1)}%)` : "N/A";
  document.getElementById("trainMetrics").innerHTML =
    `<strong>Model:</strong> ${m.model_type.toUpperCase()} &nbsp;|&nbsp; ` +
    `<strong>Samples:</strong> ${m.num_samples}<br/>` +
    `<strong>Hold-out Accuracy:</strong> ${(m.holdout_accuracy * 100).toFixed(1)}% &nbsp;|&nbsp; ` +
    `<strong>5-Fold CV:</strong> ${cvText}<br/>` +
    `<strong>Classes:</strong> ${m.classes.join(", ")}`;
}

async function finishRecording() {
  recording = false;
  const res = await fetch("/api/dataset/record", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label: recLabel, frames: recFrames, wrist_path: recWrists }),
  });
  const data = await res.json();
  document.getElementById("recStatus").textContent = `Saved ${data.label} (${data.count} total)`;
  loadTrainerState();
}

document.getElementById("recordSeqBtn").addEventListener("click", () => {
  if (!running) {
    alert("Start the camera in Live Studio first.");
    return;
  }
  const lbl = document.getElementById("recLabel").value.trim().toUpperCase();
  if (!lbl) {
    alert("Enter a gesture label first.");
    return;
  }
  recLabel = lbl;
  recFrames = [];
  recWrists = [];
  document.getElementById("recBar").style.width = "0%";
  document.getElementById("recStatus").textContent = "Recording…";
  recording = true;
});

document.getElementById("trainBtn").addEventListener("click", async () => {
  const modelType = document.getElementById("modelTypeSelect").value;
  document.getElementById("trainMetrics").textContent = "Training sequence classifier…";
  const res = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_type: modelType }),
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById("trainMetrics").textContent = `Error: ${data.detail}`;
    return;
  }
  renderMetrics(data);
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "reload_model" }));
  }
});

async function runTranslate() {
  const txt = document.getElementById("translateInput").value.trim();
  const box = document.getElementById("translateCards");
  if (!txt) {
    box.innerHTML = '<span class="muted">Enter a word or phrase above.</span>';
    return;
  }
  const res = await fetch(`/api/translate?text=${encodeURIComponent(txt)}`);
  const data = await res.json();
  box.innerHTML = (data.cards || [])
    .map(
      (c) =>
        `<div class="chip ${c.type === "word" ? "single" : "two-hand"}" style="padding:10px 14px;border-radius:10px;">` +
        `<strong>${c.token}</strong><div class="muted" style="margin-top:4px;">${c.instruction}</div></div>`
    )
    .join("");
}

document.getElementById("translateBtn").addEventListener("click", runTranslate);
document.getElementById("translateInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runTranslate();
});

document.getElementById("micInputBtn").addEventListener("click", () => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    alert("Speech recognition is supported in Chrome / Edge.");
    return;
  }
  const rec = new SR();
  rec.lang = "en-US";
  rec.onresult = (e) => {
    document.getElementById("translateInput").value = e.results[0][0].transcript;
    runTranslate();
  };
  rec.start();
});

async function loadAnalytics() {
  const res = await fetch("/api/analytics");
  const d = await res.json();
  const kinds = Object.entries(d.by_kind || {}).map(([k, v]) => `${k}: ${v}`).join(" | ") || "none";
  document.getElementById("analyticsSummary").innerHTML =
    `<strong>Frames Processed:</strong> ${d.frames_processed}<br/>` +
    `<strong>Committed Gestures:</strong> ${d.total_committed}<br/>` +
    `<strong>Avg Confidence:</strong> ${(d.avg_confidence * 100).toFixed(1)}%<br/>` +
    `<strong>Avg Latency:</strong> ${d.avg_latency_ms} ms<br/>` +
    `<strong>Breakdown:</strong> ${kinds}`;

  document.getElementById("topSignsList").innerHTML = (d.top_signs || []).length
    ? d.top_signs.map((s) => `<li><strong>${s.label}</strong><span class="muted">${s.count}x</span></li>`).join("")
    : '<li class="muted">No signs committed yet.</li>';
}

document.getElementById("refreshAnalyticsBtn").addEventListener("click", loadAnalytics);
