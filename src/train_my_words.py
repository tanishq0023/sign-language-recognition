"""Train your personal word model from your recordings (src/record_signs.py).

- Starts from the 250-sign Kaggle model (transfer learning), so ~25 recordings per word are enough.
- Mixes in Kaggle clips of the same signs (from other signers) where the word exists there.
- Adds an "_other" class from Kaggle's remaining signs, so random movements are not typed as words.
- Validation = a held-out part of YOUR recordings: this is the accuracy you should see live.

    python src/train_my_words.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import my_words  # noqa: E402
from sequences import make_features  # noqa: E402
from train_words import augment  # noqa: E402

USER_REPEAT = 8            # your clips count this many times (they are the camera/person that matters)
KAGGLE_PER_WORD = 300      # extra clips per word from other signers
OTHER_CLIPS = 3000         # size of the "_other" class
VAL_FRACTION = 0.2


def load_user_clips(labels):
    X, y, missing = [], [], []
    for idx, label in enumerate(labels):
        files = sorted((config.MY_WORDS_DIR / label.replace(" ", "_")).glob("*.npy"))
        feats = [f for f in (make_features(np.load(p), config.SEQ_FRAMES) for p in files) if f is not None]
        if not feats:
            missing.append(label)
        X += feats
        y += [idx] * len(feats)
    return np.array(X, np.float32).reshape(-1, config.SEQ_FRAMES, 140), np.array(y, np.int32), missing


def load_kaggle(labels, other_idx, rng):
    if not config.WORDS_NPZ.exists():
        print("(no Kaggle sequences.npz - training on your recordings only)")
        return np.zeros((0, config.SEQ_FRAMES, 140), np.float32), np.zeros(0, np.int32)
    d = np.load(config.WORDS_NPZ)
    kx, ky, knames = d["X"], d["y"], list(d["labels"])
    to_mine = {knames.index(k): labels.index(w) for w, _, k in my_words.WORDS if k in knames and w in labels}
    picks, targets = [], []
    for kidx, mine in to_mine.items():
        sel = np.flatnonzero(ky == kidx)
        sel = rng.choice(sel, min(KAGGLE_PER_WORD, len(sel)), replace=False)
        picks.append(sel)
        targets += [mine] * len(sel)
    others = np.flatnonzero(~np.isin(ky, list(to_mine)))
    sel = rng.choice(others, min(OTHER_CLIPS, len(others)), replace=False)
    picks.append(sel)
    targets += [other_idx] * len(sel)
    idx = np.concatenate(picks)
    order = np.argsort(idx)                     # sorted reads are faster from the npz array
    return kx[idx[order]].astype(np.float32), np.array(targets, np.int32)[order]


def build(num_classes):
    if config.WORD_MODEL_PATH.exists():         # reuse everything the 250-sign model learned
        base = tf.keras.models.load_model(config.WORD_MODEL_PATH)
        features = base.layers[-2].output       # last layer before the 250-way softmax
        out = tf.keras.layers.Dense(num_classes, activation="softmax", name="my_words")(features)
        model, lr = tf.keras.Model(base.input, out), 3e-4
        print("Starting from the 250-sign Kaggle model.")
    else:
        from model import build_word_model
        model, lr = build_word_model(num_classes, config.SEQ_FRAMES, 140), 1e-3
        print("No Kaggle word model found - training from scratch.")
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=config.MY_WORDS_EPOCHS)
    args = parser.parse_args()
    rng = np.random.default_rng(config.SEED)
    tf.keras.utils.set_random_seed(config.SEED)

    ux, uy, missing = load_user_clips(my_words.labels())
    if missing:
        print(f"No recordings yet for: {', '.join(missing)} (they are left out)")
    recorded = [w for w in my_words.labels() if w not in missing]
    if len(recorded) < 2:
        sys.exit("Record at least 2 words first: python src/record_signs.py")
    # re-index to the recorded words only, plus the "_other" class
    remap = {my_words.labels().index(w): i for i, w in enumerate(recorded)}
    uy = np.array([remap[v] for v in uy], np.int32)
    labels = recorded + [my_words.OTHER]
    other_idx = len(labels) - 1

    # hold out part of every word's recordings for an honest score
    val_mask = np.zeros(len(uy), bool)
    for c in np.unique(uy):
        idx = rng.permutation(np.flatnonzero(uy == c))
        val_mask[idx[:max(1, int(round(len(idx) * VAL_FRACTION)))] if len(idx) >= 4 else []] = True
    kx, ky = load_kaggle(labels, other_idx, rng)

    tx = np.concatenate([np.repeat(ux[~val_mask], USER_REPEAT, axis=0), kx])
    ty = np.concatenate([np.repeat(uy[~val_mask], USER_REPEAT), ky])
    vx, vy = ux[val_mask], uy[val_mask]
    counts = np.bincount(ty, minlength=len(labels))
    weights = {i: len(ty) / (len(labels) * max(c, 1)) for i, c in enumerate(counts)}
    print(f"{len(recorded)} words | your clips: {(~val_mask).sum()} train, {val_mask.sum()} test | "
          f"Kaggle extra: {len(kx)} (incl. {OTHER_CLIPS} '_other')")

    train_ds = (tf.data.Dataset.from_tensor_slices((tx, ty)).shuffle(len(tx), seed=config.SEED)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(128).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((vx, vy)).batch(256)

    model = build(len(labels))
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        # the test set is small, so don't trust an early lucky epoch: train at least 12 epochs first
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True,
                                         start_from_epoch=12),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=weights,
              callbacks=callbacks, verbose=2)

    pred = model.predict(vx, verbose=0).argmax(1)
    print(f"\nAccuracy on your held-out recordings: {(pred == vy).mean():.1%} ({len(vy)} clips)")
    for c, label in enumerate(recorded):
        m = vy == c
        if m.any():
            wrong = [labels[p] for p in pred[m] if p != c]
            print(f"  {label:10s} {(pred[m] == c).mean():5.0%}" + (f"   confused with: {', '.join(wrong)}" if wrong else ""))

    model.save(config.MY_WORDS_MODEL_PATH)
    config.MY_WORDS_LABELS_PATH.write_text(json.dumps(labels, indent=2))
    print(f"\nSaved {config.MY_WORDS_MODEL_PATH.name} - run python src/app.py and press M.")


if __name__ == "__main__":
    main()
