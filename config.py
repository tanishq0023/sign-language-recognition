"""Central configuration for the Sign Language Recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
# Kaggle ASL Alphabet dataset, stored inside the project in data/raw/
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train"   # A/ B/ ... del/ nothing/ space/
TEST_DIR = RAW_DIR / "asl_alphabet_test" / "asl_alphabet_test"      # A_test.jpg, B_test.jpg, ...
DATASET_PATH_FILE = DATA_DIR / "dataset_path.txt"  # fallback: written by download_data.py (kagglehub)
PROCESSED_DIR = DATA_DIR / "processed"  # MediaPipe hand crops, one folder per label
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "sign_cnn.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

# Landmark model (recommended): a CNN over MediaPipe's 21 hand landmarks.
# Landmarks ignore background, lighting and skin tone, so it works far better on new webcams.
LANDMARK_DIR = DATA_DIR / "landmarks"          # <label>/*.npy, arrays of shape (N, 21, 3)
LANDMARK_MODEL_PATH = MODEL_DIR / "landmark_cnn.keras"
LANDMARK_LABELS_PATH = MODEL_DIR / "landmark_labels.json"
LANDMARK_EPOCHS = 60
CUSTOM_SAMPLE_REPEAT = 5   # your own recordings count 5x, so they are not drowned out by Kaggle data

# Kaggle dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
KAGGLE_DATASET = "grassknoted/asl-alphabet"

# Image fed to the CNN
IMG_SIZE = 64
CROP_PADDING = 0.25          # extra margin around the MediaPipe hand box

# Dataset building
MAX_IMAGES_PER_CLASS = 1000  # Kaggle has 3000/class; 1000 is plenty and much faster

# Word signs recorded with src/collect_words.py
WORD_SIGNS = ["HELLO", "THANKS", "YES", "NO", "PLEASE", "I_LOVE_YOU"]
WORD_SAMPLES = 300

# Control classes from the Kaggle dataset
SPACE_LABEL = "space"
DELETE_LABEL = "del"
NOTHING_LABEL = "nothing"

# Training
BATCH_SIZE = 64
EPOCHS = 30
VAL_SPLIT = 0.2
SEED = 42

# Real-time recognition
CONFIDENCE_THRESHOLD = 0.70
HOLD_SECONDS = 0.4           # how long a sign must stay the top prediction before it is typed
USE_LANDMARK_MODEL = True    # False = use the image CNN (models/sign_cnn.keras) instead
CAMERA_INDEX = 0

# ---- Word signs (Google "Isolated Sign Language Recognition", Kaggle competition asl-signs) ----
WORDS_DIR = DATA_DIR / "asl-signs"
WORDS_ZIP = WORDS_DIR / "asl-signs.zip"          # 40 GB competition download (can be deleted after prepare)
WORDS_NPZ = WORDS_DIR / "sequences.npz"          # compact preprocessed clips (~1 GB)
WORD_MODEL_PATH = MODEL_DIR / "word_cnn.keras"
WORD_LABELS_PATH = MODEL_DIR / "word_labels.json"
SEQ_FRAMES = 32               # every clip is resampled to this many frames
WORD_EPOCHS = 80
WORD_CONFIDENCE = 0.45        # 250 classes: lower threshold than for letters

# ---- Your own word signs (record with src/record_signs.py, train with src/train_my_words.py) ----
MY_WORDS_DIR = DATA_DIR / "my_words"             # raw recorded clips: <word>/<timestamp>.npy
MY_WORDS_MODEL_PATH = MODEL_DIR / "my_words_cnn.keras"
MY_WORDS_LABELS_PATH = MODEL_DIR / "my_words_labels.json"
MY_WORDS_SAMPLES = 25         # recordings per word (more = better; 2 sessions on different days is best)
MY_WORDS_EPOCHS = 60
MY_WORD_CONFIDENCE = 0.60
WORD_MAX_SECONDS = 3.5        # longest sign; the clip is cut here
