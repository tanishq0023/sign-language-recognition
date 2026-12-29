"""Run MediaPipe over every Kaggle image (in parallel) and save the hand landmarks.

Output: data/landmarks/<label>/kaggle.npy with shape (N, 21, 3).
The `nothing` class is skipped: in the app, "no hand detected" already means nothing.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

_detector = None


def _init_worker():
    global _detector
    from hand_detector import HandDetector
    _detector = HandDetector(static_image_mode=True, detection_confidence=0.3)


def _process(path):
    from landmarks import to_array
    img = cv2.imread(path)
    if img is None:
        return None
    lm = _detector.detect(img)
    if lm is None:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lm = _detector.detect(img)
        if lm is None:
            return None
    return to_array(lm, img.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(mp.cpu_count() - 2, 1))
    args = parser.parse_args()

    if not (config.TRAIN_DIR / "A").is_dir():
        sys.exit(f"Kaggle training folder not found: {config.TRAIN_DIR}")
    classes = sorted(p.name for p in config.TRAIN_DIR.iterdir()
                     if p.is_dir() and p.name != config.NOTHING_LABEL)
    start = time.time()
    with mp.Pool(args.workers, initializer=_init_worker) as pool:
        for label in classes:
            files = sorted(str(f) for f in (config.TRAIN_DIR / label).iterdir()
                           if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
            results = [r for r in pool.imap(_process, files, chunksize=32) if r is not None]
            out = config.LANDMARK_DIR / label
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "kaggle.npy", np.stack(results).astype(np.float32))
            print(f"  {label:>8}: {len(results):4d}/{len(files)} hands found  "
                  f"({time.time() - start:.0f}s elapsed)", flush=True)
    print(f"Saved landmarks to {config.LANDMARK_DIR}\nNext: python src/train_landmarks.py")


if __name__ == "__main__":
    main()
