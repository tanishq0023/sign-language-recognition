"""Shared feature extraction for moving word signs (training data and live webcam use the same code).

Raw input per frame: 49 points (x, y), NaN when missing:
    0-20  left hand, 21-41 right hand, 42-48 pose (nose, L/R shoulder, L/R elbow, L/R wrist)
Output per clip: (SEQ_FRAMES, 140) float32 =
    49 points relative to the shoulders (98)  +  dominant hand shape relative to its wrist (42)
"""
import numpy as np

POSE_IDS = [0, 11, 12, 13, 14, 15, 16]          # MediaPipe pose indices we keep
N_POINTS = 49
LH, RH, POSE = slice(0, 21), slice(21, 42), slice(42, 49)
_POSE_SWAP = [0, 2, 1, 4, 3, 6, 5]              # left <-> right body points when mirroring
FEATURES = 140


def make_features(raw, n_frames):
    """raw: (T, 49, 2) with NaNs. Returns (n_frames, 140) float32, or None if no hand is visible."""
    raw = np.asarray(raw, np.float32).copy()
    left_seen = np.isfinite(raw[:, LH, 0]).any(axis=1)
    right_seen = np.isfinite(raw[:, RH, 0]).any(axis=1)
    if not (left_seen.any() or right_seen.any()):
        return None

    # Put the dominant (most visible) hand in the right-hand slot, so left-handed signers look the same.
    if left_seen.sum() > right_seen.sum():
        raw[..., 0] = 1.0 - raw[..., 0]
        raw = np.concatenate([raw[:, RH], raw[:, LH], raw[:, POSE][:, _POSE_SWAP]], axis=1)
        left_seen, right_seen = right_seen, left_seen

    raw = raw[left_seen | right_seen]                   # keep only frames where a hand is visible

    # Body frame: centre between the shoulders, scale = shoulder width.
    shoulders = raw[:, POSE][:, [1, 2]]
    if np.isfinite(shoulders).all(axis=-1).any():
        centre = np.nanmean(shoulders.reshape(-1, 2), axis=0)
        width = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1))
    else:                                               # no shoulders: fall back to the hand itself
        centre = np.nanmean(raw.reshape(-1, 2), axis=0)
        width = np.nan
    if not np.isfinite(width) or width < 1e-3:
        width = 0.3
    body = (raw - centre) / width                       # (T, 49, 2)

    # Hand shape: dominant hand relative to its wrist, scaled to unit size.
    hand = raw[:, RH] - raw[:, RH][:, :1]
    size = np.nanmax(np.linalg.norm(hand, axis=-1), axis=1, keepdims=True)
    hand = hand / np.where(np.isfinite(size) & (size > 1e-6), size, 1.0)[..., None]

    feats = np.concatenate([body.reshape(len(body), -1), hand.reshape(len(hand), -1)], axis=1)
    return resample(np.nan_to_num(feats, nan=0.0), n_frames)


def resample(x, n_frames):
    """Linear time interpolation of (T, F) to (n_frames, F)."""
    t = len(x)
    if t == 1:
        return np.repeat(x, n_frames, axis=0).astype(np.float32)
    pos = np.linspace(0, t - 1, n_frames)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None]
    return (x[lo] * (1 - w) + x[hi] * w).astype(np.float32)


def from_kaggle_frame_table(xy_543):
    """(T, 543, 2) Kaggle layout (face 0-467, left 468-488, pose 489-521, right 522-542) -> (T, 49, 2)."""
    return np.concatenate([xy_543[:, 468:489], xy_543[:, 522:543],
                           xy_543[:, [489 + i for i in POSE_IDS]]], axis=1)


# The Kaggle word videos store y about 1.19x stretched relative to real proportions
# (measured from hand-bone geometry over 300k frames). Live frames are rescaled to match.
TRAIN_Y_STRETCH = 1.19


def from_holistic(result, frame_shape=None):
    """MediaPipe Holistic result for one frame -> (49, 2) with NaNs for missing parts.

    frame_shape (h, w): webcam coords are rescaled so their proportions match the training videos.
    """
    out = np.full((N_POINTS, 2), np.nan, np.float32)
    for lms, sl in ((result.left_hand_landmarks, LH), (result.right_hand_landmarks, RH)):
        if lms is not None:
            out[sl] = [[p.x, p.y] for p in lms.landmark]
    if result.pose_landmarks is not None:
        pts = result.pose_landmarks.landmark
        out[POSE] = [[pts[i].x, pts[i].y] for i in POSE_IDS]
    if frame_shape is not None:
        h, w = frame_shape[:2]
        out[:, 1] *= (h / w) * TRAIN_Y_STRETCH
    return out
