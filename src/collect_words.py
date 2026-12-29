"""Record your own word signs (or extra samples for any label) from the webcam.

    python src/collect_words.py                 # walk through every word in config.WORD_SIGNS
    python src/collect_words.py --label HELLO   # just one label (any name, e.g. a weak letter "M")

Controls: SPACE start/pause recording, N skip to the next label, Q quit.
Move your hand around a little while recording (distance, angle, position) for variety.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import numpy as np  # noqa: E402

from hand_detector import HandDetector  # noqa: E402
from landmarks import to_array  # noqa: E402
from preprocess import to_model_image  # noqa: E402


def record_label(cap, detector, label, target):
    out_dir = config.PROCESSED_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("*.png")))
    goal = count + target
    recording, frame_no = False, 0
    points = []          # landmark samples for the landmark model

    def save_points():
        if points:
            lm_dir = config.LANDMARK_DIR / label
            lm_dir.mkdir(parents=True, exist_ok=True)
            np.save(lm_dir / f"custom_{int(time.time())}.npy", np.stack(points).astype(np.float32))

    while count < goal:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            save_points()
            return False
        frame = cv2.flip(frame, 1)
        view = frame.copy()
        landmarks = detector.detect(frame)
        frame_no += 1

        if landmarks is not None:
            crop, (x1, y1, x2, y2) = detector.crop(frame, landmarks, config.CROP_PADDING)
            detector.draw(view, landmarks)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0) if recording else (0, 200, 255), 2)
            if recording and crop is not None and frame_no % 2 == 0:
                cv2.imwrite(str(out_dir / f"{label}_{int(time.time() * 1000)}.png"),
                            to_model_image(crop, config.IMG_SIZE))
                points.append(to_array(landmarks, frame.shape))
                count += 1

        status = "RECORDING" if recording else "paused - press SPACE"
        cv2.rectangle(view, (0, 0), (view.shape[1], 70), (30, 30, 30), -1)
        cv2.putText(view, f"Sign: {label.replace('_', ' ')}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(view, f"{status}   {count}/{goal}   [N] next  [Q] quit", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if recording else (0, 200, 255), 2)
        cv2.imshow("Collect signs", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key == ord("n"):
            break
        elif key in (ord("q"), 27):
            save_points()
            return False
    save_points()
    print(f"{label}: {count} samples in {out_dir} (+ landmarks in {config.LANDMARK_DIR / label})")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="record only this label")
    parser.add_argument("--samples", type=int, default=config.WORD_SAMPLES)
    args = parser.parse_args()
    labels = [args.label] if args.label else config.WORD_SIGNS

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. On macOS, allow camera access for your terminal / VS Code.")
    detector = HandDetector()
    try:
        for label in labels:
            if not record_label(cap, detector, label, args.samples):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
    print("Next: python src/train_landmarks.py")


if __name__ == "__main__":
    main()
