"""Record your own moving word signs from the webcam (for the personal word model).

    python src/record_signs.py                      # every word in src/my_words.py
    python src/record_signs.py --words "hello,want"  # only some words
    python src/record_signs.py --samples 40          # more recordings per word

How it works: lower your hands -> screen turns green "GO" -> make the sign -> lower your hands.
Each sign is saved automatically, exactly the way the app will cut it live.
Sit so your head, shoulders and both hands fit in the picture.
Vary it a little: closer / further, slightly left / right, a bit faster / slower.

Keys: SPACE pause/resume   U undo last recording   N skip word   Q quit
Already-recorded words are skipped, so you can stop and continue later.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import my_words  # noqa: E402
from word_mode import HolisticTracker, SignSegmenter  # noqa: E402

ARM_SECONDS = 0.4          # hands must be down this long before the next recording
GREEN, AMBER, RED, WHITE, DARK = (80, 200, 80), (0, 190, 255), (60, 60, 230), (255, 255, 255), (30, 30, 30)


def word_dir(label):
    return config.MY_WORDS_DIR / label.replace(" ", "_")


def count(label):
    d = word_dir(label)
    return len(list(d.glob("*.npy"))) if d.exists() else 0


def text(img, s, org, scale=0.8, color=WHITE, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, DARK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", help="comma-separated subset of the words in src/my_words.py")
    parser.add_argument("--samples", type=int, default=config.MY_WORDS_SAMPLES)
    args = parser.parse_args()

    words = my_words.labels()
    if args.words:
        wanted = [w.strip().lower() for w in args.words.split(",")]
        unknown = [w for w in wanted if w not in words]
        if unknown:
            print(f"Not in src/my_words.py (add them there first): {unknown}")
        words = [w for w in words if w in wanted]
    if not words:
        sys.exit("No words to record.")

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. On macOS, allow camera access for your terminal / VS Code.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    tracker, seg = HolisticTracker(), SignSegmenter()
    print(__doc__)

    i = 0
    while i < len(words) and count(words[i]) >= args.samples:
        i += 1
    state, paused, hand_gone_at, last_saved, flash, flash_until = "LOWER", False, time.time(), None, "", 0.0

    try:
        while i < len(words):
            label = words[i]
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            frame = cv2.flip(frame, 1)              # same mirrored view as the app
            view = frame.copy()
            points, hand = tracker.process(frame, view)
            now = time.time()

            if paused:
                seg.reset()
            elif state == "LOWER":                  # wait until the hands have been down a moment
                if hand:
                    hand_gone_at = now
                elif now - hand_gone_at > ARM_SECONDS:
                    state = "GO"
                    seg.reset()
            else:
                clip = seg.update(points, hand, now)
                state = "RECORDING" if seg.frames else state
                if clip is not None or (state == "RECORDING" and not seg.frames):
                    if clip is not None:
                        d = word_dir(label)
                        d.mkdir(parents=True, exist_ok=True)
                        last_saved = d / f"{int(now * 1000)}.npy"
                        np.save(last_saved, clip.astype(np.float32))
                        flash, flash_until = f"saved ({len(clip)} frames)", now + 0.8
                    else:
                        flash, flash_until = "too short - try again", now + 1.2
                    state, hand_gone_at = "LOWER", now

            n = count(label)
            if n >= args.samples:                   # word done -> next unfinished word
                flash, flash_until = f"'{label}' done!", now + 1.5
                i += 1
                while i < len(words) and count(words[i]) >= args.samples:
                    i += 1
                state, last_saved = "LOWER", None
                continue

            # ---- UI ----
            h, w = view.shape[:2]
            colour = {"LOWER": AMBER, "GO": GREEN, "RECORDING": RED}[state]
            cv2.rectangle(view, (0, 0), (w, 120), DARK, -1)
            text(view, label.upper(), (20, 60), 1.8, WHITE, 4)
            text(view, f"{n}/{args.samples}", (w - 170, 60), 1.4, WHITE, 3)
            text(view, my_words.hint(label), (20, 102), 0.8, (210, 210, 210), 2)
            status = "PAUSED (space)" if paused else {"LOWER": "lower your hands...", "GO": "GO - make the sign",
                                                      "RECORDING": "recording... lower hands to finish"}[state]
            cv2.rectangle(view, (0, h - 60), (w, h), DARK, -1)
            cv2.circle(view, (30, h - 30), 14, AMBER if paused else colour, -1)
            text(view, status, (55, h - 20), 0.9, WHITE, 2)
            text(view, f"word {i + 1}/{len(words)}   U undo  N skip  Q quit", (w - 560, h - 20), 0.6)
            if now < flash_until:
                text(view, flash, (w // 2 - 200, h // 2), 1.3, GREEN if "saved" in flash or "done" in flash else AMBER, 3)
            cv2.imshow("Record signs", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                state, hand_gone_at = "LOWER", now
            elif key == ord("u") and last_saved is not None and last_saved.exists():
                last_saved.unlink()
                last_saved, flash, flash_until = None, "last recording deleted", now + 1.0
            elif key == ord("n"):
                i, state, last_saved = i + 1, "LOWER", None
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print("\nRecorded so far:")
    for label in my_words.labels():
        print(f"  {label:10s} {count(label):3d}")
    print("\nNext: python src/train_my_words.py")


if __name__ == "__main__":
    main()
