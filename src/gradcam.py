"""Step 4: Grad-CAM shows which parts of a leaf the model looked at."""
import argparse

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

import config as c
from data import load_classes


def gradcam(model, image):
    """image: array (224, 224, 3) with values 0-255. Returns (overlay, class index, confidence)."""
    names = [layer.name for layer in model.layers]
    base_index = next(i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.Model))

    x = tf.convert_to_tensor(image[None], dtype=tf.float32)
    for layer in model.layers[1:base_index]:  # preprocessing (augmentation is off here)
        x = layer(x, training=False)
    features = model.layers[base_index](x, training=False)

    with tf.GradientTape() as tape:
        tape.watch(features)
        y = features
        for name in names[base_index + 1:]:
            y = model.get_layer(name)(y, training=False)
        index = int(tf.argmax(y[0]))
        target = y[:, index]

    # Use the log of the probability so very confident predictions still give gradients.
    grads = tape.gradient(target, features) / (target[:, None, None, None] + 1e-8)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0]
    heat = (heat / (tf.reduce_max(heat) + 1e-8)).numpy()

    heat = Image.fromarray(np.uint8(heat * 255)).resize((c.IMG_SIZE, c.IMG_SIZE), Image.BILINEAR)
    colours = matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255
    overlay = np.uint8(0.6 * image + 0.4 * colours)
    return overlay, index, float(y[0, index])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()

    classes = load_classes()
    model = tf.keras.models.load_model(c.MODELS / f"{args.name}.keras")
    folder = c.REPORTS / args.name / "gradcam"
    folder.mkdir(parents=True, exist_ok=True)

    # Study mistakes on validation photos, so the test set stays untouched.
    frame = pd.read_csv(c.PROCESSED / "field_val.csv")
    saved = 0
    for row in frame.sample(frac=1, random_state=c.SEED).itertuples():
        image = np.array(Image.open(c.ROOT / row.path).resize((c.IMG_SIZE, c.IMG_SIZE)), dtype=np.float32)
        overlay, index, confidence = gradcam(model, image)
        if classes[index] == row.label:
            continue
        pair = np.hstack([np.uint8(image), overlay])
        Image.fromarray(pair).save(folder / f"{saved:02d}_true-{row.label}_pred-{classes[index]}.png")
        saved += 1
        if saved == args.count:
            break
    print(f"Saved {saved} images to {folder}")


if __name__ == "__main__":
    main()
