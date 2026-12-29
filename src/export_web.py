"""Export the trained models to TensorFlow.js for the browser version (web/).

    python src/export_web.py
Writes web/models/letters/ and web/models/words/ (graph models) plus the label files.
"""
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

for name in ("tensorflow_decision_forests", "tensorflow_hub", "jax", "flax"):   # optional extras of the
    if name not in sys.modules:                                                  # converter, unused here
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)

import tensorflow as tf  # noqa: E402
from tensorflowjs.converters import tf_saved_model_conversion_v2 as tfjs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = config.ROOT / "web" / "models"


def export(model_path, labels_path, name):
    model = tf.keras.models.load_model(model_path)
    with tempfile.TemporaryDirectory() as tmp:
        model.export(tmp)                                   # TF SavedModel with a serving signature
        dest = OUT / name
        shutil.rmtree(dest, ignore_errors=True)
        tfjs.convert_tf_saved_model(tmp, str(dest), signature_def="serving_default",
                                    saved_model_tags="serve", quantization_dtype_map={"float16": "*"})
    labels = json.loads(Path(labels_path).read_text())
    (dest / "labels.json").write_text(json.dumps(labels))
    size = sum(f.stat().st_size for f in dest.iterdir()) / 1e6
    print(f"{name}: input {model.input_shape}, {len(labels)} labels, {size:.1f} MB -> {dest}")


if __name__ == "__main__":
    export(config.LANDMARK_MODEL_PATH, config.LANDMARK_LABELS_PATH, "letters")
    words = config.MY_WORDS_MODEL_PATH if config.MY_WORDS_MODEL_PATH.exists() else config.WORD_MODEL_PATH
    wlabels = config.MY_WORDS_LABELS_PATH if config.MY_WORDS_MODEL_PATH.exists() else config.WORD_LABELS_PATH
    export(words, wlabels, "words")
    if config.MY_WORDS_MODEL_PATH.exists():                 # how-to hints for the word list on the page
        import my_words
        (OUT / "words" / "hints.json").write_text(json.dumps({w: h for w, h, _ in my_words.WORDS}))
