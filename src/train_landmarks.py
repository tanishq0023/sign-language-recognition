"""Train the landmark CNN on data/landmarks/ (Kaggle + any samples you recorded yourself)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from model import build_landmark_model  # noqa: E402
from train import save_plots  # noqa: E402


def load_data():
    X, y, labels = [], [], []
    for i, d in enumerate(sorted(p for p in config.LANDMARK_DIR.iterdir() if p.is_dir())):
        arrays = []
        for f in sorted(d.glob("*.npy")):
            a = np.load(f)
            if f.name.startswith("custom"):
                a = np.concatenate([a] * config.CUSTOM_SAMPLE_REPEAT)
            arrays.append(a)
        if not arrays:
            continue
        data = np.concatenate(arrays)
        labels.append(d.name)
        X.append(data)
        y.append(np.full(len(data), len(labels) - 1))
        print(f"  {d.name:>10}: {len(data)} samples")
    return np.concatenate(X).astype(np.float32), np.concatenate(y), labels


def augment(x, y):
    """Random rotation, per-axis stretch, mirror (other hand) and jitter, like different people."""
    theta = tf.random.uniform([], -0.3, 0.3)
    c, s = tf.cos(theta), tf.sin(theta)
    rot = tf.stack([tf.stack([c, -s, 0.0]), tf.stack([s, c, 0.0]), tf.constant([0.0, 0.0, 1.0])])
    x = tf.matmul(x, rot, transpose_b=True)
    x = x * tf.random.uniform([3], 0.85, 1.15)
    flip = tf.where(tf.random.uniform([]) < 0.5, -1.0, 1.0)
    x = x * tf.stack([flip, 1.0, 1.0])
    x = x + tf.random.normal(tf.shape(x), stddev=0.02)
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.LANDMARK_EPOCHS)
    args = parser.parse_args()
    if not config.LANDMARK_DIR.exists():
        sys.exit("No landmarks. Run python src/extract_landmarks.py first.")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y, labels = load_data()
    print(f"{len(X)} samples, {len(labels)} classes")
    config.LANDMARK_LABELS_PATH.write_text(json.dumps(labels, indent=2))
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=config.VAL_SPLIT,
                                                stratify=y, random_state=config.SEED)
    counts = np.bincount(y_tr, minlength=len(labels))
    class_weight = {i: float(len(y_tr) / (len(labels) * max(c, 1))) for i, c in enumerate(counts)}

    train_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr)).shuffle(len(X_tr), seed=config.SEED)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(256).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(256)

    model = build_landmark_model(len(labels))
    model.summary()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(config.LANDMARK_MODEL_PATH), monitor="val_accuracy",
                                           save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=2)

    y_pred = np.argmax(model.predict(X_val, batch_size=1024, verbose=0), axis=1)
    print(f"\nValidation accuracy: {np.mean(y_pred == y_val):.4f}")
    save_plots(history, y_val, y_pred, labels, prefix="landmark_")
    print(f"Saved model to {config.LANDMARK_MODEL_PATH}\nNext: python src/app.py")


if __name__ == "__main__":
    main()
