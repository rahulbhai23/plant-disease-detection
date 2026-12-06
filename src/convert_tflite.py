"""Step 5: shrink the model with TensorFlow Lite and compare size and F1."""
import argparse
import json
import tempfile

import numpy as np
import tensorflow as tf

import config as c
from data import load_classes, make_dataset, read_split
from evaluate import metrics_for


def convert(model, quantize):
    with tempfile.TemporaryDirectory() as folder:
        model.export(folder)  # SavedModel is the reliable route to TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(folder)
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
        return converter.convert()


def evaluate_tflite(content, split_name, classes):
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    y_true, y_pred = [], []
    for images, labels in make_dataset(read_split(split_name), classes).unbatch():
        interpreter.set_tensor(input_index, images.numpy()[None].astype(np.float32))
        interpreter.invoke()
        y_pred.append(int(interpreter.get_tensor(output_index).argmax()))
        y_true.append(int(labels))
    return metrics_for(y_true, y_pred)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    args = p.parse_args()

    classes = load_classes()
    model = tf.keras.models.load_model(c.MODELS / f"{args.name}.keras")
    results = {}
    # Both are TFLite files, so the size comparison is fair.
    for label, quantize in (("original", False), ("quantized", True)):
        content = convert(model, quantize)
        results[label] = {"size_mb": len(content) / 1e6,
                          "test": evaluate_tflite(content, "test", classes),
                          "field_test": evaluate_tflite(content, "field_test", classes)}
        if quantize:
            (c.MODELS / "model.tflite").write_bytes(content)

    reduction = 100 * (1 - results["quantized"]["size_mb"] / results["original"]["size_mb"])
    results["size_reduction_percent"] = reduction
    out = c.REPORTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "tflite.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
