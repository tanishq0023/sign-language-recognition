"""Live recognition of moving word signs: MediaPipe Holistic + the temporal word CNN.

A sign is cut out automatically: frames are collected while a hand is visible, and the clip is
classified when the hands drop out of view (or after WORD_MAX_SECONDS). Lower your hands between signs.
The recorder (record_signs.py) uses the same HolisticTracker and SignSegmenter, so recorded clips
look exactly like live ones.

Uses your personal model (models/my_words_cnn.keras) if it exists, else the 250-sign Kaggle model.
"""
import json
import time

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

import config
from sequences import from_holistic, make_features

_holistic = mp.solutions.holistic
_draw = mp.solutions.drawing_utils
_styles = mp.solutions.drawing_styles

END_AFTER_SECONDS = 0.35      # hands out of view this long = sign finished
MIN_FRAMES = 6
OTHER = "_other"


class HolisticTracker:
    """Runs Holistic on a (mirrored) BGR frame, draws it, returns (points (49,2), hand_visible)."""

    def __init__(self):
        self.holistic = _holistic.Holistic(model_complexity=1, min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)

    def process(self, frame_bgr, view):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.holistic.process(rgb)
        for lms in (res.left_hand_landmarks, res.right_hand_landmarks):
            if lms is not None:
                _draw.draw_landmarks(view, lms, _holistic.HAND_CONNECTIONS,
                                     _styles.get_default_hand_landmarks_style(),
                                     _styles.get_default_hand_connections_style())
        if res.pose_landmarks is not None:
            _draw.draw_landmarks(view, res.pose_landmarks, _holistic.POSE_CONNECTIONS)
        hand_visible = res.left_hand_landmarks is not None or res.right_hand_landmarks is not None
        return from_holistic(res, frame_bgr.shape), hand_visible

    def close(self):
        self.holistic.close()


class SignSegmenter:
    """Collects frames while a hand is visible; returns the finished clip when the hands drop."""

    def __init__(self):
        self.frames, self.last_hand, self.started = [], 0.0, 0.0

    def update(self, points, hand_visible, now=None):
        now = time.time() if now is None else now
        if hand_visible:
            if not self.frames:
                self.started = now
            self.frames.append(points)
            self.last_hand = now
        if self.frames and (now - self.last_hand > END_AFTER_SECONDS
                            or now - self.started > config.WORD_MAX_SECONDS):
            clip, self.frames = self.frames, []
            return np.stack(clip) if len(clip) >= MIN_FRAMES else None
        return None

    @property
    def elapsed(self):
        return time.time() - self.started if self.frames else 0.0

    def reset(self):
        self.frames = []


class WordRecognizer:
    def __init__(self):
        if config.MY_WORDS_MODEL_PATH.exists():
            path, labels_path = config.MY_WORDS_MODEL_PATH, config.MY_WORDS_LABELS_PATH
            self.threshold, self.kind = config.MY_WORD_CONFIDENCE, "your own words"
        else:
            path, labels_path = config.WORD_MODEL_PATH, config.WORD_LABELS_PATH
            self.threshold, self.kind = config.WORD_CONFIDENCE, "Kaggle 250 signs"
        model = tf.keras.models.load_model(path)
        self.predict = tf.function(lambda x: model(x, training=False))
        self.labels = json.loads(labels_path.read_text())
        self.tracker = HolisticTracker()
        self.segmenter = SignSegmenter()
        self.preview = []             # live top-3 while signing

    def _classify(self, clip):
        feats = make_features(clip, config.SEQ_FRAMES)
        if feats is None:
            return None
        probs = self.predict(tf.constant(feats[np.newaxis])).numpy()[0]
        return [(self.labels[i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]

    def process(self, frame_bgr, view):
        """Returns (top3 for display, finished word or None, seconds into the current sign)."""
        points, hand_visible = self.tracker.process(frame_bgr, view)
        clip = self.segmenter.update(points, hand_visible)
        frames = self.segmenter.frames
        if frames and len(frames) % 5 == 0 and len(frames) >= MIN_FRAMES:
            self.preview = self._classify(np.stack(frames)) or []

        finished = None
        if clip is not None:
            top = self._classify(clip)
            if top and top[0][0] != OTHER and top[0][1] >= self.threshold:
                finished = top[0][0]
            self.preview = top or []
        return self.preview, finished, self.segmenter.elapsed

    def close(self):
        self.tracker.close()
