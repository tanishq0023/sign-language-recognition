"""Real-time sign language to text (and speech).

Keys:  M switch mode (SPELL letters / WORDS)   S speak sentence   A toggle auto-speak
       C clear   BACKSPACE delete   SPACE add space   Q / ESC quit
SPELL: hold a letter still. Lower your hand briefly between repeated letters (the "LL" in HELLO).
WORDS: make the whole sign, then lower your hands; the word is recognised when the hands leave the view.
"""
import json
import os
import sys
import time
import warnings
from collections import deque

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # hide TensorFlow / MediaPipe log noise
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore")
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hand_detector import HandDetector  # noqa: E402
from landmarks import to_array  # noqa: E402
from preprocess import to_batch, to_model_image  # noqa: E402
from tts import Speaker  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, WHITE, GREY, DARK, AMBER = (80, 200, 80), (255, 255, 255), (170, 170, 170), (30, 30, 30), (0, 190, 255)


class SentenceBuilder:
    """Applies accepted signs to the running text."""

    def __init__(self, speaker):
        self.text = ""
        self.speaker = speaker
        self.auto_speak = True

    def last_word(self):
        words = self.text.split()
        return words[-1] if words else ""

    def apply(self, label):
        if label == config.NOTHING_LABEL:
            return
        if label == config.DELETE_LABEL:
            self.backspace()
        elif label == config.SPACE_LABEL:
            self.add_space()
        elif len(label) == 1:                       # a letter
            self.text += label.upper()
        else:                                       # a whole-word sign
            if self.text and not self.text.endswith(" "):
                self.text += " "
            word = label.replace("_", " ").title()
            self.text += word + " "
            if self.auto_speak:
                self.speaker.speak(word)

    def apply_word(self, word):
        """A recognised word sign from WORDS mode."""
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.text += word + " "
        if self.auto_speak:
            self.speaker.speak(word)

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            if self.auto_speak:
                self.speaker.speak(self.last_word())
            self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""


class Stabilizer:
    """Accepts a label once it has stayed the confident top-1 prediction for HOLD_SECONDS."""

    def __init__(self):
        self.probs = deque(maxlen=4)
        self.candidate, self.since = None, 0.0
        self.last_accepted, self.released = None, True

    def hand_gone(self):
        self.probs.clear()
        self.candidate = None
        self.released = True

    def update(self, probs):
        """Returns (smoothed probs, label idx, confidence, progress 0..1, accepted idx or None)."""
        now = time.time()
        self.probs.append(probs)
        avg = np.mean(self.probs, axis=0)
        idx, conf = int(np.argmax(avg)), float(np.max(avg))

        if conf < config.CONFIDENCE_THRESHOLD:
            self.candidate = None
            return avg, idx, conf, 0.0, None
        if idx != self.candidate:
            self.candidate, self.since = idx, now
            if idx != self.last_accepted:
                self.released = True        # a different sign in between allows a repeat later

        blocked = idx == self.last_accepted and not self.released
        progress = 1.0 if blocked else min((now - self.since) / config.HOLD_SECONDS, 1.0)
        accepted = None
        if not blocked and progress >= 1.0:
            accepted = idx
            self.last_accepted, self.released = idx, False
        return avg, idx, conf, progress, accepted


def pretty(label):
    return {config.SPACE_LABEL: "SPACE", config.DELETE_LABEL: "DELETE",
            config.NOTHING_LABEL: "-"}.get(label, label.replace("_", " "))


def draw_ui(view, label, conf, progress, builder, hand_found, top3=(), fps=0.0, mode="SPELL"):
    h, w = view.shape[:2]
    # top panel: prediction and confidence
    cv2.rectangle(view, (0, 0), (w, 64), DARK, -1)
    if hand_found and label is not None:
        cv2.putText(view, pretty(label), (12, 46), FONT, 1.4, WHITE, 3)
        bx = 260
        cv2.putText(view, f"{conf * 100:4.0f}%", (bx, 26), FONT, 0.6, GREY, 1)
        cv2.rectangle(view, (bx, 34), (bx + 200, 48), GREY, 1)
        color = GREEN if conf >= config.CONFIDENCE_THRESHOLD else AMBER
        cv2.rectangle(view, (bx, 34), (bx + int(200 * conf), 48), color, -1)
        cv2.rectangle(view, (bx + 220, 34), (bx + 220 + int(120 * progress), 48), GREEN, -1)
        cv2.rectangle(view, (bx + 220, 34), (bx + 340, 48), GREY, 1)
        cv2.putText(view, "hold" if mode == "SPELL" else "signing", (bx + 220, 26), FONT, 0.6, GREY, 1)
    else:
        cv2.putText(view, "Show your hand to the camera", (12, 42), FONT, 0.8, GREY, 2)
    for i, (name, p) in enumerate(top3):       # what the model is thinking, for debugging
        cv2.putText(view, f"{pretty(name):>8} {p * 100:3.0f}%", (w - 200, 100 + 26 * i),
                    FONT, 0.6, WHITE if i == 0 else GREY, 2)
    cv2.putText(view, f"{fps:4.1f} fps", (w - 120, 50), FONT, 0.5, GREY, 1)
    cv2.putText(view, f"MODE: {mode}  [M]", (w - 200, h - 100), FONT, 0.6, AMBER, 2)
    auto = "auto-speak ON" if builder.auto_speak else "auto-speak OFF"
    cv2.putText(view, auto, (w - 170, 26), FONT, 0.55, GREEN if builder.auto_speak else GREY, 1)

    # bottom panel: sentence and key help
    cv2.rectangle(view, (0, h - 80), (w, h), DARK, -1)
    text = builder.text + "_"
    while text and cv2.getTextSize(text, FONT, 1.0, 2)[0][0] > w - 24:
        text = text[1:]                       # keep the most recent part visible
    cv2.putText(view, text, (12, h - 42), FONT, 1.0, WHITE, 2)
    cv2.putText(view, "[M] mode  [S] speak  [A] auto  [C] clear  [Bksp] delete  [Space] space  [Q] quit",
                (12, h - 12), FONT, 0.5, GREY, 1)


def load_model():
    if config.USE_LANDMARK_MODEL and config.LANDMARK_MODEL_PATH.exists():
        path, labels_path, kind = config.LANDMARK_MODEL_PATH, config.LANDMARK_LABELS_PATH, "landmark"
    elif config.MODEL_PATH.exists():
        path, labels_path, kind = config.MODEL_PATH, config.LABELS_PATH, "image"
    else:
        sys.exit("No trained model. Run python src/train_landmarks.py (or src/train.py) first.")
    model = tf.keras.models.load_model(path)
    predict = tf.function(lambda x: model(x, training=False))   # ~2x faster than eager calls
    print(f"Using the {kind} model: {path.name}")
    return kind, predict, json.loads(labels_path.read_text())


def main():
    kind, predict, labels = load_model()
    words = None
    if config.MY_WORDS_MODEL_PATH.exists() or config.WORD_MODEL_PATH.exists():
        from word_mode import WordRecognizer
        words = WordRecognizer()
        n = len([w for w in words.labels if not w.startswith("_")])
        print(f"Word model loaded ({words.kind}): {n} signs (press M to switch)")
    mode = "SPELL"

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. On macOS, allow camera access for your terminal / VS Code.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detector = HandDetector(detection_confidence=0.6, tracking_confidence=0.5)
    speaker = Speaker()
    builder = SentenceBuilder(speaker)
    stab = Stabilizer()
    fps, last = 0.0, time.time()
    print(__doc__)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            frame = cv2.flip(frame, 1)            # mirror view feels natural
            view = frame.copy()

            if mode == "WORDS":
                top3, word, elapsed = words.process(frame, view)
                if word is not None:
                    builder.apply_word(word)
                label, conf = (top3[0] if top3 else (None, 0.0))
                progress = min(elapsed / 1.5, 1.0)
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                draw_ui(view, label, conf, progress, builder, bool(top3) or elapsed > 0, top3, fps, mode)
                cv2.imshow("Sign Language Recognition", view)
                key = cv2.waitKey(1) & 0xFF
                if handle_key(key, builder, speaker) == "quit":
                    break
                if key == ord("m"):
                    mode = "SPELL"
                continue

            landmarks = detector.detect(frame)
            label, conf, progress, top3 = None, 0.0, 0.0, []

            if landmarks is None:
                stab.hand_gone()
            else:
                crop, (x1, y1, x2, y2) = detector.crop(frame, landmarks, config.CROP_PADDING)
                detector.draw(view, landmarks)
                if kind == "landmark":
                    x = to_array(landmarks, frame.shape)[np.newaxis]
                elif crop is not None:
                    x = to_batch(to_model_image(crop, config.IMG_SIZE))
                else:
                    x = None
                if x is not None:
                    probs = predict(tf.constant(x)).numpy()[0]
                    avg, idx, conf, progress, accepted = stab.update(probs)
                    label = labels[idx]
                    top3 = [(labels[i], float(avg[i])) for i in np.argsort(avg)[::-1][:3]]
                    if accepted is not None:
                        builder.apply(labels[accepted])
                    color = GREEN if conf >= config.CONFIDENCE_THRESHOLD else AMBER
                    cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_ui(view, label, conf, progress, builder, landmarks is not None, top3, fps, mode)
            cv2.imshow("Sign Language Recognition", view)

            key = cv2.waitKey(1) & 0xFF
            if handle_key(key, builder, speaker) == "quit":
                break
            if key == ord("m"):
                if words is None:
                    print("No word model yet: record with python src/record_signs.py, then python src/train_my_words.py")
                else:
                    mode = "WORDS"
                    stab.hand_gone()
    finally:
        cap.release()
        detector.close()
        if words is not None:
            words.close()
        cv2.destroyAllWindows()


def handle_key(key, builder, speaker):
    if key in (ord("q"), 27):
        return "quit"
    if key == ord("s"):
        speaker.speak(builder.text)
    elif key == ord("a"):
        builder.auto_speak = not builder.auto_speak
    elif key == ord("c"):
        builder.clear()
    elif key in (8, 127):
        builder.backspace()
    elif key == ord(" "):
        builder.add_space()
    return None


if __name__ == "__main__":
    main()
