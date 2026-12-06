"""Step 3: precision, recall, F1 and confusion matrix on lab and field photos."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)

import config as c
from data import load_classes, make_dataset, read_split


def metrics_for(y_true, y_pred):
    """Macro scores over the classes that exist in this split."""
    labels = sorted(set(y_true))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1)}


def score(model, split_name, classes):
    frame = read_split(split_name)
    probs = model.predict(make_dataset(frame, classes), verbose=0)
    y_true = np.array([classes.index(label) for label in frame.label])
    y_pred = probs.argmax(axis=1)
    return {"metrics": metrics_for(y_true, y_pred), "y_true": y_true, "y_pred": y_pred,
            "confidence": probs.max(axis=1), "frame": frame}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    args = p.parse_args()

    classes = load_classes()
    model = tf.keras.models.load_model(c.MODELS / f"{args.name}.keras")
    out = c.REPORTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    for split_name in ("test", "field_test"):
        r = score(model, split_name, classes)
        summary[split_name] = r["metrics"]
        labels = sorted(set(r["y_true"]) | set(r["y_pred"]))
        names = [classes[i] for i in labels]

        report = classification_report(r["y_true"], r["y_pred"], labels=labels,
                                       target_names=names, zero_division=0)
        (out / f"{split_name}_report.txt").write_text(report)

        fig, ax = plt.subplots(figsize=(18, 18))
        ConfusionMatrixDisplay.from_predictions(
            r["y_true"], r["y_pred"], labels=labels, display_labels=names,
            xticks_rotation=90, ax=ax, colorbar=False)
        fig.tight_layout()
        fig.savefig(out / f"{split_name}_confusion_matrix.png", dpi=120)
        plt.close(fig)

        wrong = r["y_true"] != r["y_pred"]
        pd.DataFrame({
            "path": r["frame"].path[wrong],
            "actual": [classes[i] for i in r["y_true"][wrong]],
            "predicted": [classes[i] for i in r["y_pred"][wrong]],
            "confidence": r["confidence"][wrong],
        }).sort_values("confidence", ascending=False).to_csv(out / f"{split_name}_mistakes.csv", index=False)

    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(summary).round(4))


if __name__ == "__main__":
    main()
