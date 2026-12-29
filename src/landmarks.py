"""Turn MediaPipe hand landmarks into a position-, size- and aspect-independent (21, 3) array."""
import numpy as np


def to_array(landmarks, frame_shape):
    """MediaPipe landmarks -> (21, 3) float32 in pixel-like units (fixes non-square frames)."""
    h, w = frame_shape[:2]
    pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks.landmark], np.float32)
    return normalize(pts)


def normalize(pts):
    """Wrist at the origin, hand scaled so its farthest point is at distance 1."""
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    return pts / max(scale, 1e-6)
