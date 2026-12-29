"""CNN that classifies 64x64 grayscale hand crops."""
import tensorflow as tf
from tensorflow.keras import layers


def build_model(num_classes, img_size=64):
    augment = tf.keras.Sequential([
        # Horizontal flip = the same sign made with the other hand (or a mirrored camera).
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.12),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomContrast(0.2),
    ], name="augmentation")

    def conv_block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        return layers.MaxPooling2D()(x)

    inputs = layers.Input(shape=(img_size, img_size, 1))
    x = augment(inputs)                  # active only during training
    x = layers.Rescaling(1.0 / 255)(x)
    x = conv_block(x, 32)
    x = conv_block(x, 64)
    x = conv_block(x, 128)
    x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="sign_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_landmark_model(num_classes, num_points=21, dims=3):
    """1D CNN over the 21 hand landmarks (wrist, then thumb, index, middle, ring, pinky joints)."""
    inputs = layers.Input(shape=(num_points, dims))
    x = inputs
    for filters in (64, 128, 128):
        x = layers.Conv1D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.Flatten()(x)                  # keep joint positions: which finger matters
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="landmark_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_word_model(num_classes, n_frames=32, n_features=140, width=256):
    """Temporal 1D CNN: convolutions slide over time, so the model learns how the hands move."""
    inputs = layers.Input(shape=(n_frames, n_features))
    x = layers.Dense(width)(inputs)                       # per-frame embedding
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    for dilation in (1, 2, 4, 1):
        skip = x
        x = layers.Conv1D(width, 5, padding="same", dilation_rate=dilation, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Add()([x, skip])                       # residual connection
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(width, activation="swish")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="word_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")])
    return model
