// Browser version of src/app.py: MediaPipe (hands + pose) -> landmark features -> TF.js CNNs -> text + speech.
// Same settings and logic as the Python app (config.py, app.py Stabilizer, word_mode.py segmenter).
import {
  FilesetResolver, HandLandmarker, PoseLandmarker, DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { handToArray, framePoints, makeFeatures, SEQ_FRAMES, FEATURES } from "./features.js";

const tf = window.tf;
const CFG = {
  CONFIDENCE: 0.70,      // letters: config.CONFIDENCE_THRESHOLD
  HOLD_SECONDS: 2.4,     // letters: config.HOLD_SECONDS
  SMOOTH: 4,             // letters: frames averaged
  WORD_CONFIDENCE: 0.60, // words: config.MY_WORD_CONFIDENCE
  END_AFTER: 0.35,       // words: hands out of view this long = sign finished
  MIN_FRAMES: 6,
  WORD_MAX: 3.5,         // words: config.WORD_MAX_SECONDS
};
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
const POSE_MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";

const $ = (id) => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const frame = document.createElement("canvas"), fctx = frame.getContext("2d", { willReadFrequently: false });
const video = document.createElement("video");
video.playsInline = true; video.muted = true;

let hands, pose, letters, words, mode = "SPELL";

// ---------------------------------------------------------------- speech + sentence
const speaker = {
  speak(text) {
    if (!text || !window.speechSynthesis) return;
    const u = new SpeechSynthesisUtterance(text.toLowerCase());
    u.lang = "en-US";
    speechSynthesis.speak(u);
  },
};

const sentence = {
  text: "", auto: true,
  lastWord() { const w = this.text.trim().split(/\s+/); return w[w.length - 1] || ""; },
  letter(label) {
    if (label === "del") this.backspace();
    else if (label === "space") this.space();
    else if (label !== "nothing") this.text += label.toUpperCase();
    render();
  },
  word(w) {
    if (this.text && !this.text.endsWith(" ")) this.text += " ";
    this.text += w + " ";
    if (this.auto) speaker.speak(w);
    render();
  },
  space() {
    if (this.text && !this.text.endsWith(" ")) {
      if (this.auto) speaker.speak(this.lastWord());
      this.text += " ";
    }
    render();
  },
  backspace() { this.text = this.text.slice(0, -1); render(); },
  clear() { this.text = ""; render(); },
};

function render() {
  const el = $("text");
  el.textContent = sentence.text;
  const caret = document.createElement("span");
  caret.className = "caret"; caret.textContent = "_";
  el.appendChild(caret);
  $("auto").textContent = `Auto-speak ${sentence.auto ? "on" : "off"} `;
  $("auto").appendChild(Object.assign(document.createElement("kbd"), { textContent: "A" }));
  $("auto").classList.toggle("on", sentence.auto);
}

// ---------------------------------------------------------------- letters: time-based stabilizer
const stab = {
  probs: [], candidate: null, since: 0, lastAccepted: null, released: true,
  handGone() { this.probs = []; this.candidate = null; this.released = true; },
  update(p) {
    const now = performance.now() / 1000;
    this.probs.push(p);
    if (this.probs.length > CFG.SMOOTH) this.probs.shift();
    const avg = p.map((_, k) => this.probs.reduce((s, q) => s + q[k], 0) / this.probs.length);
    let idx = 0;
    avg.forEach((v, k) => { if (v > avg[idx]) idx = k; });
    const conf = avg[idx];
    if (conf < CFG.CONFIDENCE) { this.candidate = null; return { avg, idx, conf, progress: 0, accepted: null }; }
    if (idx !== this.candidate) {
      this.candidate = idx; this.since = now;
      if (idx !== this.lastAccepted) this.released = true;   // a different sign in between allows a repeat
    }
    const blocked = idx === this.lastAccepted && !this.released;
    const progress = blocked ? 1 : Math.min((now - this.since) / CFG.HOLD_SECONDS, 1);
    let accepted = null;
    if (!blocked && progress >= 1) { accepted = idx; this.lastAccepted = idx; this.released = false; }
    return { avg, idx, conf, progress, accepted };
  },
};

// ---------------------------------------------------------------- words: sign segmenter
const seg = {
  frames: [], lastHand: 0, started: 0,
  update(points, handVisible, now) {
    if (handVisible) {
      if (!this.frames.length) this.started = now;
      this.frames.push(points);
      this.lastHand = now;
    }
    if (this.frames.length && (now - this.lastHand > CFG.END_AFTER || now - this.started > CFG.WORD_MAX)) {
      const clip = this.frames; this.frames = [];
      return clip.length >= CFG.MIN_FRAMES ? clip : null;
    }
    return null;
  },
  elapsed(now) { return this.frames.length ? now - this.started : 0; },
  reset() { this.frames = []; },
};
let preview = [];

// ---------------------------------------------------------------- models
async function loadModel(name) {
  const [model, labels] = await Promise.all([
    tf.loadGraphModel(`models/${name}/model.json`),
    fetch(`models/${name}/labels.json`).then((r) => r.json()),
  ]);
  return { model, labels };
}

function predict(m, data, shape) {
  return tf.tidy(() => Array.from(m.model.predict(tf.tensor(data, shape)).dataSync()));
}

function top3(labels, probs) {
  return probs.map((p, i) => [labels[i], p]).sort((a, b) => b[1] - a[1]).slice(0, 3);
}

async function createLandmarker(Kind, vision, opts) {
  try {
    return await Kind.createFromOptions(vision, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "GPU" } });
  } catch (e) {
    console.warn("GPU delegate failed, using CPU", e);
    return Kind.createFromOptions(vision, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "CPU" } });
  }
}

async function init() {
  const status = $("status"), start = $("start");
  try {
    await tf.ready();
    const vision = await FilesetResolver.forVisionTasks(MP);
    [hands, pose, letters, words] = await Promise.all([
      createLandmarker(HandLandmarker, vision, {
        baseOptions: { modelAssetPath: HAND_MODEL }, runningMode: "VIDEO", numHands: 2,
        minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      }),
      createLandmarker(PoseLandmarker, vision, {
        baseOptions: { modelAssetPath: POSE_MODEL }, runningMode: "VIDEO", numPoses: 1,
        minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      }),
      loadModel("letters"),
      loadModel("words"),
    ]);
    // warm up the CNNs so the first real prediction is fast
    predict(letters, new Float32Array(63), [1, 21, 3]);
    predict(words, new Float32Array(SEQ_FRAMES * FEATURES), [1, SEQ_FRAMES, FEATURES]);
    fetch("models/words/hints.json").then((r) => (r.ok ? r.json() : {})).then(showWordList).catch(() => {});
    start.disabled = false;
    start.textContent = "Start camera";
  } catch (e) {
    console.error(e);
    status.textContent = "Could not load the models: " + e.message;
    start.textContent = "Reload to retry";
    start.disabled = false;
    start.onclick = () => location.reload();
  }
}

function showWordList(hints) {
  const ul = $("wordList");
  words.labels.filter((w) => !w.startsWith("_")).forEach((w) => {
    const li = document.createElement("li");
    li.innerHTML = `<b></b> <span></span>`;
    li.querySelector("b").textContent = w;
    li.querySelector("span").textContent = hints[w] ? `– ${hints[w]}` : "";
    ul.appendChild(li);
  });
}

async function startCamera() {
  const start = $("start");
  start.disabled = true; start.textContent = "Starting camera…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    if (window.speechSynthesis) speechSynthesis.speak(new SpeechSynthesisUtterance(""));  // unlock speech
    $("overlay").classList.add("hidden");
    requestAnimationFrame(loop);
  } catch (e) {
    $("status").textContent = "Camera not available: " + e.message + ". Allow camera access for this site and try again.";
    start.disabled = false; start.textContent = "Try again";
  }
}

// ---------------------------------------------------------------- hands -> holistic-style left/right slots
// Holistic (used for training) takes each hand from the region of the matching pose wrist
// (pose 15 / 16, on the mirrored picture). Do the same with the separate hand + pose models.
function assignHands(res, poseLms, w, h) {
  const list = res.landmarks;
  let left = null, right = null;
  if (!list.length) return [left, right];
  if (poseLms) {
    const d = (a, b) => Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);
    const pl = poseLms[15], pr = poseLms[16];
    if (list.length === 1) {
      if (d(list[0][0], pl) <= d(list[0][0], pr)) left = list[0]; else right = list[0];
    } else {
      const [a, b] = list;
      if (d(a[0], pl) + d(b[0], pr) <= d(a[0], pr) + d(b[0], pl)) { left = a; right = b; } else { left = b; right = a; }
    }
  } else {
    list.forEach((lm, i) => {
      const name = res.handednesses[i]?.[0]?.categoryName;
      if (name === "Right") left = left || lm; else right = right || lm;
    });
  }
  return [left, right];
}

// ---------------------------------------------------------------- main loop
let lastTs = 0, fps = 0, lastFrame = performance.now();
const drawer = new DrawingUtils(ctx);

function loop() {
  if (video.readyState >= 2) step();
  requestAnimationFrame(loop);
}

function step() {
  const w = video.videoWidth, h = video.videoHeight;
  if (frame.width !== w) { frame.width = view.width = w; frame.height = view.height = h; }
  fctx.save(); fctx.translate(w, 0); fctx.scale(-1, 1); fctx.drawImage(video, 0, 0, w, h); fctx.restore();  // mirror
  ctx.drawImage(frame, 0, 0);

  let ts = performance.now();
  if (ts <= lastTs) ts = lastTs + 1;
  lastTs = ts;
  const now = ts / 1000;
  const handRes = hands.detectForVideo(frame, ts);
  for (const lm of handRes.landmarks) {
    drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#4cc76a", lineWidth: 3 });
    drawer.drawLandmarks(lm, { color: "#ffffff", radius: 3 });
  }

  let label = null, conf = 0, progress = 0, top = [];
  if (mode === "SPELL") {
    if (handRes.landmarks.length) {
      const p = predict(letters, handToArray(handRes.landmarks[0], w, h), [1, 21, 3]);
      const r = stab.update(p);
      label = letters.labels[r.idx]; conf = r.conf; progress = r.progress;
      top = top3(letters.labels, r.avg);
      if (r.accepted !== null) sentence.letter(letters.labels[r.accepted]);
    } else stab.handGone();
  } else {
    const poseRes = pose.detectForVideo(frame, ts);
    const poseLms = poseRes.landmarks[0] || null;
    if (poseLms) drawer.drawConnectors(poseLms, PoseLandmarker.POSE_CONNECTIONS, { color: "rgba(255,255,255,.5)", lineWidth: 2 });
    const [lh, rh] = assignHands(handRes, poseLms, w, h);
    const visible = !!(lh || rh);
    const clip = seg.update(framePoints(lh, rh, poseLms, w, h), visible, now);
    if (seg.frames.length && seg.frames.length % 5 === 0 && seg.frames.length >= CFG.MIN_FRAMES) {
      preview = classify(seg.frames) || preview;
    }
    if (clip) {
      const t = classify(clip);
      if (t && t[0][0] !== "_other" && t[0][1] >= CFG.WORD_CONFIDENCE) sentence.word(t[0][0]);
      preview = t || [];
    }
    top = preview;
    if (top.length) { [label, conf] = top[0]; }
    progress = Math.min(seg.elapsed(now) / 1.5, 1);
  }

  const dt = ts - lastFrame; lastFrame = ts;
  fps = 0.9 * fps + 0.1 * (1000 / Math.max(dt, 1));
  drawHud(label, conf, progress, top);
}

function classify(frames) {
  const f = makeFeatures(frames);
  if (!f) return null;
  return top3(words.labels, predict(words, f, [1, SEQ_FRAMES, FEATURES]));
}

const pretty = (l) => (l === "_other" ? "(other)" : l === "del" ? "DELETE" : l === "space" ? "SPACE" : l);

function drawHud(label, conf, progress, top) {
  $("label").textContent = label ? pretty(label) : mode === "SPELL" ? "Show your hand" : "Sign a word";
  const threshold = mode === "SPELL" ? CFG.CONFIDENCE : CFG.WORD_CONFIDENCE;
  $("conf").style.width = `${(conf * 100).toFixed(0)}%`;
  $("conf").classList.toggle("ok", conf >= threshold);
  $("confPct").textContent = label ? `${(conf * 100).toFixed(0)}%` : "";
  $("hold").style.width = `${(progress * 100).toFixed(0)}%`;
  $("holdName").textContent = mode === "SPELL" ? "hold" : "signing";
  $("fps").textContent = `${fps.toFixed(0)} fps`;
  const ol = $("top3");
  ol.replaceChildren(...top.map(([n, p]) => {
    const li = document.createElement("li");
    li.append(Object.assign(document.createElement("span"), { textContent: pretty(n) }),
              Object.assign(document.createElement("span"), { textContent: `${(p * 100).toFixed(0)}%` }));
    return li;
  }));
}

// ---------------------------------------------------------------- controls
function setMode(m) {
  mode = m;
  $("modeSpell").classList.toggle("active", m === "SPELL");
  $("modeWords").classList.toggle("active", m === "WORDS");
  stab.handGone(); seg.reset(); preview = [];
}

$("start").onclick = startCamera;
$("modeSpell").onclick = () => setMode("SPELL");
$("modeWords").onclick = () => setMode("WORDS");
$("speak").onclick = () => speaker.speak(sentence.text);
$("auto").onclick = () => { sentence.auto = !sentence.auto; render(); };
$("space").onclick = () => sentence.space();
$("back").onclick = () => sentence.backspace();
$("clear").onclick = () => sentence.clear();
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "m") setMode(mode === "SPELL" ? "WORDS" : "SPELL");
  else if (k === "s") speaker.speak(sentence.text);
  else if (k === "a") { sentence.auto = !sentence.auto; render(); }
  else if (k === "c") sentence.clear();
  else if (k === "backspace") sentence.backspace();
  else if (k === " ") sentence.space();
  else return;
  e.preventDefault();
  document.activeElement?.blur?.();
});

render();
init();
