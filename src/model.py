"""Transfer-learning model: pretrained backbone + new classification layer."""
import tensorflow as tf
from tensorflow.keras import layers

import config as c

BACKBONES = ("efficientnet", "mobilenet")


def build_model(backbone, num_classes, augment=False):
    shape = (c.IMG_SIZE, c.IMG_SIZE, 3)
    inputs = tf.keras.Input(shape=shape)
    x = inputs
    if augment:  # active only during training
        x = layers.RandomFlip("horizontal_and_vertical")(x)
        x = layers.RandomRotation(0.2)(x)
        x = layers.RandomZoom(0.3)(x)
        x = layers.RandomContrast(0.3)(x)
        x = layers.RandomBrightness(0.2)(x)

    if backbone == "efficientnet":
        # EfficientNet scales pixels internally, so it takes 0-255 directly.
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=shape)
    else:
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects -1 to 1
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=shape)

    base.trainable = False
    x = base(x, training=False)  # keeps BatchNorm statistics frozen
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    return tf.keras.Model(inputs, outputs), base


def unfreeze_top(base, count=30):
    """Make the last layers trainable (BatchNorm layers stay frozen)."""
    base.trainable = True
    for layer in base.layers[:-count]:
        layer.trainable = False
    for layer in base.layers[-count:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
