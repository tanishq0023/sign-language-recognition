"""Classify a single image file:  python src/predict_image.py path/to/hand.jpg"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hand_detector import HandDetector  # noqa: E402
from preprocess import to_batch, to_model_image  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Cannot read {sys.argv[1]}")
    model = tf.keras.models.load_model(config.MODEL_PATH)
    labels = json.loads(config.LABELS_PATH.read_text())

    detector = HandDetector(static_image_mode=True, detection_confidence=0.3)
    landmarks = detector.detect(img)
    crop = detector.crop(img, landmarks, config.CROP_PADDING)[0] if landmarks else None
    if crop is None:
        print("No hand detected; classifying the whole image.")
        crop = img
    probs = model(to_batch(to_model_image(crop, config.IMG_SIZE)), training=False).numpy()[0]
    for i in np.argsort(probs)[::-1][:3]:
        print(f"{labels[i]:>12}  {probs[i]:.3f}")


if __name__ == "__main__":
    main()
