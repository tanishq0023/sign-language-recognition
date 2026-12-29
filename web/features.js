// Feature extraction, ported line-for-line from src/landmarks.py and src/sequences.py.
// It must match the Python exactly, because the models were trained on the Python features.

export const SEQ_FRAMES = 32;
export const POSE_IDS = [0, 11, 12, 13, 14, 15, 16];
export const N_POINTS = 49;               // 0-20 left hand, 21-41 right hand, 42-48 pose
export const FEATURES = 140;
export const TRAIN_Y_STRETCH = 1.19;      // see sequences.py
const POSE_SWAP = [0, 2, 1, 4, 3, 6, 5];

// ---------- letters: one hand, (21, 3) ----------
export function handToArray(landmarks, w, h) {
  const pts = landmarks.map((p) => [p.x * w, p.y * h, p.z * w]);
  const [wx, wy, wz] = pts[0];
  let scale = 0;
  for (const p of pts) {
    p[0] -= wx; p[1] -= wy; p[2] -= wz;
    scale = Math.max(scale, Math.hypot(p[0], p[1]));
  }
  scale = Math.max(scale, 1e-6);
  return Float32Array.from(pts.flatMap((p) => [p[0] / scale, p[1] / scale, p[2] / scale]));
}

// ---------- words: one frame -> 49 points (x, y), NaN when missing ----------
// leftHand / rightHand: 21 landmarks or null; pose: 33 landmarks or null. Coordinates are 0..1
// on the mirrored frame, like MediaPipe Holistic in the Python app.
export function framePoints(leftHand, rightHand, pose, w, h) {
  const out = new Float32Array(N_POINTS * 2).fill(NaN);
  const put = (i, p) => { out[2 * i] = p.x; out[2 * i + 1] = p.y; };
  if (leftHand) leftHand.forEach((p, i) => put(i, p));
  if (rightHand) rightHand.forEach((p, i) => put(21 + i, p));
  if (pose) POSE_IDS.forEach((id, i) => put(42 + i, pose[id]));
  const ys = (h / w) * TRAIN_Y_STRETCH;
  for (let i = 1; i < out.length; i += 2) out[i] *= ys;
  return out;
}

const fin = Number.isFinite;

function nanmean(values) {
  let s = 0, n = 0;
  for (const v of values) if (fin(v)) { s += v; n++; }
  return n ? s / n : NaN;
}

// frames: array of Float32Array(98). Returns Float32Array(SEQ_FRAMES * 140) or null.
export function makeFeatures(frames, nFrames = SEQ_FRAMES) {
  let raw = frames.map((f) => Float32Array.from(f));
  const seen = (f, start) => { for (let i = start; i < start + 21; i++) if (fin(f[2 * i])) return true; return false; };
  let left = raw.map((f) => seen(f, 0));
  let right = raw.map((f) => seen(f, 21));
  const count = (a) => a.filter(Boolean).length;
  if (!count(left) && !count(right)) return null;

  // dominant (most visible) hand into the right-hand slot
  if (count(left) > count(right)) {
    raw = raw.map((f) => {
      const g = new Float32Array(98);
      const copy = (dst, src) => { g[2 * dst] = 1 - f[2 * src]; g[2 * dst + 1] = f[2 * src + 1]; };
      for (let i = 0; i < 21; i++) { copy(i, 21 + i); copy(21 + i, i); }
      for (let i = 0; i < 7; i++) copy(42 + i, 42 + POSE_SWAP[i]);
      return g;
    });
    [left, right] = [right, left];
  }
  raw = raw.filter((_, t) => left[t] || right[t]);
  const T = raw.length;

  // body frame: centre between the shoulders, scale = shoulder width
  const L = 43, R = 44;                     // pose slots of the left / right shoulder
  const shoulderOk = raw.some((f) => (fin(f[2 * L]) && fin(f[2 * L + 1])) || (fin(f[2 * R]) && fin(f[2 * R + 1])));
  let cx, cy, width;
  if (shoulderOk) {
    cx = nanmean(raw.flatMap((f) => [f[2 * L], f[2 * R]]));
    cy = nanmean(raw.flatMap((f) => [f[2 * L + 1], f[2 * R + 1]]));
    width = nanmean(raw.map((f) => Math.hypot(f[2 * L] - f[2 * R], f[2 * L + 1] - f[2 * R + 1])));
  } else {
    cx = nanmean(raw.flatMap((f) => Array.from(f).filter((_, i) => i % 2 === 0)));
    cy = nanmean(raw.flatMap((f) => Array.from(f).filter((_, i) => i % 2 === 1)));
    width = NaN;
  }
  if (!fin(width) || width < 1e-3) width = 0.3;

  const feats = raw.map((f) => {
    const row = new Float32Array(FEATURES);
    for (let i = 0; i < N_POINTS; i++) {
      row[2 * i] = (f[2 * i] - cx) / width;
      row[2 * i + 1] = (f[2 * i + 1] - cy) / width;
    }
    // hand shape: dominant hand relative to its wrist, scaled to unit size
    const wx = f[42], wy = f[43];
    let size = -Infinity;
    for (let i = 0; i < 21; i++) {
      const d = Math.hypot(f[2 * (21 + i)] - wx, f[2 * (21 + i) + 1] - wy);
      if (fin(d)) size = Math.max(size, d);
    }
    const s = fin(size) && size > 1e-6 ? size : 1;
    for (let i = 0; i < 21; i++) {
      row[98 + 2 * i] = (f[2 * (21 + i)] - wx) / s;
      row[98 + 2 * i + 1] = (f[2 * (21 + i) + 1] - wy) / s;
    }
    for (let k = 0; k < FEATURES; k++) if (!fin(row[k])) row[k] = 0;
    return row;
  });
  return resample(feats, nFrames);
}

export function resample(rows, n) {
  const T = rows.length, F = rows[0].length;
  const out = new Float32Array(n * F);
  for (let j = 0; j < n; j++) {
    const pos = T === 1 ? 0 : (j * (T - 1)) / (n - 1);
    const lo = Math.floor(pos), hi = Math.min(lo + 1, T - 1), w = pos - lo;
    for (let k = 0; k < F; k++) out[j * F + k] = rows[lo][k] * (1 - w) + rows[hi][k] * w;
  }
  return out;
}
