"""Read the Kaggle asl-signs zip directly (no unzipping) and save compact training clips.

Input : data/asl-signs/asl-signs.zip   (40 GB, from Kaggle competition "asl-signs")
Output: data/asl-signs/sequences.npz   X (N, SEQ_FRAMES, 140) float16, y, participant, labels
After this you can delete the zip to free 40 GB:  rm data/asl-signs/asl-signs.zip
"""
import argparse
import io
import json
import multiprocessing as mp
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

_zip = None


def _init(zip_path):
    global _zip
    _zip = zipfile.ZipFile(zip_path)


def _process(member):
    import pandas as pd
    from sequences import from_kaggle_frame_table, make_features
    df = pd.read_parquet(io.BytesIO(_zip.read(member)), columns=["x", "y"])
    xy = df.to_numpy(np.float32).reshape(-1, 543, 2)
    return make_features(from_kaggle_frame_table(xy), config.SEQ_FRAMES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(mp.cpu_count() - 2, 1))
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (for a quick test)")
    args = parser.parse_args()
    import pandas as pd

    with zipfile.ZipFile(config.WORDS_ZIP) as z:
        meta = pd.read_csv(io.BytesIO(z.read("train.csv")))
        sign_map = json.loads(z.read("sign_to_prediction_index_map.json"))
    if args.limit:
        meta = meta.iloc[:args.limit]
    labels = sorted(sign_map, key=sign_map.get)
    print(f"{len(meta)} clips, {len(labels)} signs, {args.workers} workers")

    X, keep, start = [], [], time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(str(config.WORDS_ZIP),)) as pool:
        for i, feats in enumerate(pool.imap(_process, meta.path.tolist(), chunksize=64)):
            if feats is not None:
                X.append(feats.astype(np.float16))
                keep.append(i)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(meta)} clips  ({time.time() - start:.0f}s)", flush=True)

    meta = meta.iloc[keep]
    np.savez_compressed(config.WORDS_NPZ, X=np.stack(X), y=meta.sign.map(sign_map).to_numpy(np.int16),
                        participant=meta.participant_id.to_numpy(np.int32), labels=np.array(labels))
    print(f"Saved {len(X)} clips to {config.WORDS_NPZ} "
          f"({config.WORDS_NPZ.stat().st_size / 1e6:.0f} MB) in {time.time() - start:.0f}s")
    print("Next: python src/train_words.py")


if __name__ == "__main__":
    main()
