"""Run MediaPipe over the Kaggle images and save 64x64 grayscale hand crops to data/processed/<label>/."""
import argparse
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hand_detector import HandDetector  # noqa: E402
from preprocess import to_model_image  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def find_train_root():
    """Folder whose subfolders are the class labels (contains A/, B/, ...)."""
    if (config.TRAIN_DIR / "A").is_dir():
        return config.TRAIN_DIR
    roots = [config.RAW_DIR]
    if config.DATASET_PATH_FILE.exists():
        roots.insert(0, Path(config.DATASET_PATH_FILE.read_text().strip()))
    for root in roots:
        for path in sorted(root.rglob("A")) if root.exists() else []:
            if path.is_dir() and (path.parent / "B").is_dir() and "test" not in path.parent.name.lower():
                return path.parent
    return None


def detect_crop(detector, img):
    landmarks = detector.detect(img)
    if landmarks is None:
        # Kaggle images are only 200x200; upscaling helps MediaPipe find small or dark hands.
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        landmarks = detector.detect(img)
        if landmarks is None:
            return None
    crop, _ = detector.crop(img, landmarks, config.CROP_PADDING)
    return crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-class", type=int, default=config.MAX_IMAGES_PER_CLASS)
    args = parser.parse_args()

    train_root = find_train_root()
    if train_root is None:
        sys.exit(f"No Kaggle training folders found. Check TRAIN_DIR in config.py "
                 f"(currently {config.TRAIN_DIR}).")
    print(f"Using images from {train_root}")

    detector = HandDetector(static_image_mode=True, detection_confidence=0.3)
    random.seed(config.SEED)
    summary = {}

    for class_dir in sorted(p for p in train_root.iterdir() if p.is_dir()):
        label = class_dir.name
        out_dir = config.PROCESSED_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        files = [f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
        random.shuffle(files)

        saved = tried = 0
        for f in files:
            if saved >= args.max_per_class:
                break
            img = cv2.imread(str(f))
            if img is None:
                continue
            tried += 1
            if label == config.NOTHING_LABEL:
                crop = img            # background-only class: keep the whole image
            else:
                crop = detect_crop(detector, img)
                if crop is None:
                    continue
            cv2.imwrite(str(out_dir / f"{f.stem}.png"), to_model_image(crop, config.IMG_SIZE))
            saved += 1

        summary[label] = saved
        rate = 100 * saved / max(tried, 1)
        print(f"  {label:>8}: saved {saved:4d} crops (hand found in {rate:5.1f}% of images tried)")

    detector.close()
    low = [k for k, v in summary.items() if v < 0.3 * args.max_per_class]
    print(f"\nTotal crops: {sum(summary.values())} across {len(summary)} classes -> {config.PROCESSED_DIR}")
    if low:
        print(f"Warning: few samples for {low}. Consider adding your own with collect_words.py --label.")
    print("Optional: record word signs with  python src/collect_words.py")
    print("Next:     python src/train.py")


if __name__ == "__main__":
    main()
