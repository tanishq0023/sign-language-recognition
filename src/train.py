"""Train the CNN on data/processed/ and save the model, labels and evaluation plots to models/."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from model import build_model  # noqa: E402


def load_datasets():
    train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
        config.PROCESSED_DIR,
        validation_split=config.VAL_SPLIT,
        subset="both",
        seed=config.SEED,
        color_mode="grayscale",
        image_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        label_mode="int",
    )
    return train_ds, val_ds


def class_weights(class_names):
    counts = np.array([len(list((config.PROCESSED_DIR / c).glob("*.png"))) for c in class_names])
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}


def save_plots(history, y_true, y_pred, class_names, prefix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for key, ax in (("accuracy", ax1), ("loss", ax2)):
        ax.plot(history.history[key], label="train")
        ax.plot(history.history[f"val_{key}"], label="validation")
        ax.set_title(key.capitalize()); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout()
    fig.savefig(config.MODEL_DIR / f"{prefix}training_history.png", dpi=120)

    fig, ax = plt.subplots(figsize=(14, 14))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=class_names, ax=ax,
        xticks_rotation=90, colorbar=False, normalize="true", values_format=".2f")
    fig.tight_layout()
    fig.savefig(config.MODEL_DIR / f"{prefix}confusion_matrix.png", dpi=120)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    (config.MODEL_DIR / f"{prefix}classification_report.txt").write_text(report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    if not config.PROCESSED_DIR.exists():
        sys.exit("No processed data. Run python src/build_dataset.py first.")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = load_datasets()
    class_names = train_ds.class_names
    print(f"{len(class_names)} classes: {class_names}")
    config.LABELS_PATH.write_text(json.dumps(class_names, indent=2))

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(2000, seed=config.SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    model = build_model(len(class_names), config.IMG_SIZE)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(config.MODEL_PATH), monitor="val_accuracy",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        class_weight=class_weights(class_names), callbacks=callbacks)

    y_true = np.concatenate([y.numpy() for _, y in val_ds])
    y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    print(f"\nValidation accuracy: {np.mean(y_true == y_pred):.4f}")
    save_plots(history, y_true, y_pred, class_names)
    print(f"Saved model to {config.MODEL_PATH}\nNext: python src/app.py")


if __name__ == "__main__":
    main()
