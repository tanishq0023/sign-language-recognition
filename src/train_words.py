"""Train the word-sign temporal CNN on data/asl-signs/sequences.npz.

Validation uses signers the model never saw in training, so the score reflects new people.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from model import build_word_model  # noqa: E402


def augment(x, y):
    """Random speed/trim, scale, shift and noise, like different signers and cameras."""
    t = tf.shape(x)[0]
    tf_ = tf.cast(t, tf.float32)
    start = tf.random.uniform([], 0.0, 0.15) * tf_
    end = tf_ - 1.0 - tf.random.uniform([], 0.0, 0.15) * tf_
    pos = tf.linspace(start, end, t)
    lo = tf.cast(tf.floor(pos), tf.int32)
    hi = tf.minimum(lo + 1, t - 1)
    w = (pos - tf.floor(pos))[:, None]
    x = tf.gather(x, lo) * (1 - w) + tf.gather(x, hi) * w
    body, hand = x[:, :98], x[:, 98:]
    # separate x/y stretch: phone (portrait) training videos vs. laptop (landscape) webcams
    body = body * tf.tile(tf.random.uniform([2], 0.8, 1.2), [49]) + tf.tile(tf.random.uniform([2], -0.1, 0.1), [49])
    hand = hand * tf.random.uniform([], 0.9, 1.1)
    x = tf.concat([body, hand], axis=1)
    mask = tf.cast(tf.not_equal(x, 0.0), tf.float32)       # keep missing points at zero
    x = (x + tf.random.normal(tf.shape(x), stddev=0.02)) * mask
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.WORD_EPOCHS)
    args = parser.parse_args()
    if not config.WORDS_NPZ.exists():
        sys.exit("No word data. Run python src/prepare_word_signs.py first.")

    d = np.load(config.WORDS_NPZ)
    X, y, groups, labels = d["X"].astype(np.float32), d["y"].astype(np.int32), d["participant"], list(d["labels"])
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.WORD_LABELS_PATH.write_text(json.dumps(labels, indent=2))

    signers = np.unique(groups)
    rng = np.random.default_rng(config.SEED)
    val_signers = rng.choice(signers, size=max(2, len(signers) // 7), replace=False)
    is_val = np.isin(groups, val_signers)
    print(f"{len(X)} clips, {len(labels)} signs, {len(signers)} signers "
          f"({len(val_signers)} held out for validation: {is_val.sum()} clips)")

    train_ds = (tf.data.Dataset.from_tensor_slices((X[~is_val], y[~is_val])).shuffle(20000, seed=config.SEED)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(256).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((X[is_val], y[is_val])).batch(512)

    model = build_word_model(len(labels), config.SEQ_FRAMES, X.shape[-1])
    model.summary()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(config.WORD_MODEL_PATH), monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    loss, acc, top5 = model.evaluate(val_ds, verbose=0)
    print(f"\nNew-signer validation: top-1 {acc:.3f}, top-5 {top5:.3f}")
    print(f"Saved model to {config.WORD_MODEL_PATH}")


if __name__ == "__main__":
    main()
