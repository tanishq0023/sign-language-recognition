"""MediaPipe Hands wrapper: finds a hand, returns its landmarks and a square crop."""
import cv2
import mediapipe as mp
import numpy as np

_mp_hands = mp.solutions.hands
_mp_draw = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles


class HandDetector:
    def __init__(self, static_image_mode=False, max_hands=1,
                 detection_confidence=0.5, tracking_confidence=0.5):
        self.hands = _mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect(self, frame_bgr):
        """Return the first hand's landmarks (MediaPipe NormalizedLandmarkList) or None."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        return result.multi_hand_landmarks[0]

    @staticmethod
    def bounding_box(landmarks, frame_shape, padding=0.25):
        """Square pixel box (x1, y1, x2, y2) around the landmarks, padded and clipped to the frame."""
        h, w = frame_shape[:2]
        xs = np.array([lm.x for lm in landmarks.landmark]) * w
        ys = np.array([lm.y for lm in landmarks.landmark]) * h
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * padding)
        half = side / 2
        x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
        x2, y2 = int(min(cx + half, w)), int(min(cy + half, h))
        return x1, y1, x2, y2

    def crop(self, frame_bgr, landmarks, padding=0.25):
        x1, y1, x2, y2 = self.bounding_box(landmarks, frame_bgr.shape, padding)
        if x2 - x1 < 10 or y2 - y1 < 10:
            return None, (x1, y1, x2, y2)
        return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    @staticmethod
    def draw(frame_bgr, landmarks):
        _mp_draw.draw_landmarks(
            frame_bgr, landmarks, _mp_hands.HAND_CONNECTIONS,
            _mp_styles.get_default_hand_landmarks_style(),
            _mp_styles.get_default_hand_connections_style(),
        )

    def close(self):
        self.hands.close()
