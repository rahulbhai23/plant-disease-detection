"""Loads the CSV splits as TensorFlow datasets."""
import json

import pandas as pd
import tensorflow as tf

import config as c


def load_classes():
    return json.loads((c.MODELS / "classes.json").read_text())


def read_split(name):
    return pd.read_csv(c.PROCESSED / f"{name}.csv")


def load_image(path):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, (c.IMG_SIZE, c.IMG_SIZE))  # pixel values 0-255


def make_dataset(frame, classes, training=False):
    paths = [str(c.ROOT / p) for p in frame.path]
    labels = [classes.index(label) for label in frame.label]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=c.SEED)
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(c.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
