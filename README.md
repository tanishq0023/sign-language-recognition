# Sign Language Recognition Using AI

Converts hand gestures from a webcam into text and reads them aloud.

- **MediaPipe Hands** finds the hand and its 21 landmarks (wrist and finger joints) in each frame.
- A **CNN** (Keras / TensorFlow) classifies the sign. Two models are included:
  - **Landmark CNN (default, recommended):** a 1D CNN over the 21 normalized landmark coordinates.
    It ignores background, lighting and skin tone, so it works on any webcam. 99.4% validation accuracy.
  - **Image CNN:** a 2D CNN over a 64×64 grayscale hand crop. 98% on Kaggle images, but it
    transfers poorly to other cameras and rooms. Kept for comparison (`USE_LANDMARK_MODEL = False`).
- **Text-to-speech** reads the sentence aloud (macOS `say`; `pyttsx3` on Windows/Linux, works offline).

Recognizes the **ASL alphabet A–Z**, the control signs **space / del / nothing** (from the Kaggle
dataset), and optional **word signs** you record yourself: Hello, Thanks, Yes, No, Please, I Love You.

```
webcam → MediaPipe 21 landmarks → normalize → landmark CNN → smoothing → sentence → speech
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
Python 3.9–3.11 is supported.

## 1. Dataset (Kaggle ASL Alphabet)

The dataset is stored inside the project:
```
data/raw/
├── asl_alphabet_train/asl_alphabet_train/   A/ B/ … Z/ del/ nothing/ space/   (3000 images each)
└── asl_alphabet_test/asl_alphabet_test/     A_test.jpg … (28 images)
```
The paths are `TRAIN_DIR` and `TEST_DIR` in `config.py`. To get the dataset on a new machine, run
`python src/download_data.py` (kagglehub), or download it from
https://www.kaggle.com/datasets/grassknoted/asl-alphabet and unzip it into `data/raw/`.

## 2. Extract landmarks and train (landmark CNN, recommended)
```bash
python src/extract_landmarks.py          # MediaPipe on all 87k images, in parallel (~6 min)
python src/train_landmarks.py            # ~3 min → models/landmark_cnn.keras
```

## 3. (Optional) Record your own signs
```bash
python src/collect_words.py              # word signs: SPACE start/pause, N next, Q quit
python src/collect_words.py --label M    # extra samples of your own hand for a weak letter
python src/train_landmarks.py            # retrain to include them
```
Word signs (`WORD_SIGNS` in `config.py`) must be held still.

## 4. (Optional) Image CNN
```bash
python src/build_dataset.py              # 64×64 hand crops into data/processed/
python src/train.py                      # → models/sign_cnn.keras
python src/predict_image.py data/raw/asl_alphabet_test/asl_alphabet_test/A_test.jpg
```

## 5. Run the real-time app
```bash
python src/app.py
```
| Key | Action |
|---|---|
| S | Speak the whole sentence |
| A | Toggle auto-speak (each finished word is spoken) |
| C | Clear |
| Backspace | Delete the last character |
| Space | Insert a space |
| Q / Esc | Quit |

Hold a sign steady until the **hold** bar fills (0.4 s, `HOLD_SECONDS` in `config.py`) and it is
added to the text. The top-3 predictions and the frame rate are shown on the right. Lower your hand
between repeated letters (e.g. the "LL" in HELLO). The `space` and `del` signs also work as gestures.

On macOS, allow camera access for Terminal / VS Code the first time
(System Settings → Privacy & Security → Camera).

## Project structure
```
config.py              all settings (paths, image size, thresholds, word list)
src/hand_detector.py   MediaPipe wrapper: detect, crop, draw
src/preprocess.py      crop → 64×64 grayscale (same for training and live)
src/download_data.py   Kaggle download
src/landmarks.py       landmark normalization (wrist origin, unit scale)
src/extract_landmarks.py  MediaPipe landmarks from Kaggle images
src/train_landmarks.py    landmark CNN training
src/build_dataset.py   MediaPipe crops from Kaggle images (image CNN)
src/collect_words.py   webcam recorder for word signs / extra samples
src/model.py           CNN architecture with built-in augmentation
src/train.py           training + evaluation plots
src/predict_image.py   classify one image
src/tts.py             background text-to-speech
src/app.py             real-time OpenCV application
```

## Tips for accuracy
- The Kaggle images come from one person. If some letters are unreliable for your hand,
  record ~200 of your own samples with `collect_words.py --label <LETTER>` and run `train_landmarks.py`.
- Use good, even lighting and keep your hand fully in the frame.
- J and Z involve motion in real ASL. Here they are recognized from their final hand shape.

## 6. Word signs (WORDS mode)

Press **M** in the app to switch between SPELL (letters) and WORDS (whole moving signs).
Make one sign, then lower your hands: the word is added when your hands leave the picture.

**Your own words (recommended).** The word list with how-to hints is in `src/my_words.py` (26 everyday words; edit freely).

```bash
python src/record_signs.py          # ~25 recordings per word; resumes where you left off
python src/train_my_words.py        # a few minutes; prints accuracy on your held-out recordings
python src/app.py                   # press M
```

Training starts from the 250-sign Kaggle model and adds Kaggle clips of the same signs, plus an
`_other` class so random movements are ignored. Without your own model the app falls back to the
250-sign Kaggle model (`src/prepare_word_signs.py` + `src/train_words.py`). Its vocabulary is a
child's first words, so it lacks many everyday signs, and it reaches only ~56% for a new signer.
