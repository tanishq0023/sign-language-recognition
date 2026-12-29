"""Download the Kaggle ASL Alphabet dataset with kagglehub (no API token needed for public datasets).

The files go to kagglehub's cache (~/.cache/kagglehub/...). The location is saved in
data/dataset_path.txt so build_dataset.py can find it. A dataset unzipped by hand into
data/raw/ also works.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def main():
    import kagglehub
    print(f"Downloading {config.KAGGLE_DATASET} (~1 GB, first time only) ...")
    path = kagglehub.dataset_download(config.KAGGLE_DATASET)
    print("Path to dataset files:", path)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.DATASET_PATH_FILE.write_text(path)
    print("Next: python src/build_dataset.py")


if __name__ == "__main__":
    main()
