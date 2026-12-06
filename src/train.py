"""Step 2: train a model and log the experiment in MLflow."""
import argparse

import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

import config as c
from data import load_classes, make_dataset, read_split
from evaluate import score
from model import BACKBONES, build_model, unfreeze_top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="name of this experiment")
    p.add_argument("--backbone", choices=BACKBONES, default="efficientnet")
    p.add_argument("--finetune", action="store_true", help="also train the top backbone layers")
    p.add_argument("--augment", action="store_true", help="use data augmentation")
    p.add_argument("--field", action="store_true", help="add PlantDoc training photos")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=5)
    args = p.parse_args()

    tf.keras.utils.set_random_seed(c.SEED)
    classes = load_classes()
    train, val = read_split("train"), read_split("val")
    if args.field:
        # Field photos are few, so repeat them to make the model notice them.
        train = pd.concat([train] + [read_split("field_train")] * 5)
        val = read_split("field_val")  # choose the best epoch on real photos

    train_ds = make_dataset(train, classes, training=True)
    val_ds = make_dataset(val, classes)

    # Balance the classes: rare classes get a higher weight.
    present = np.unique(train.label)
    weights = compute_class_weight("balanced", classes=present, y=train.label)
    class_weight = {i: 1.0 for i in range(len(classes))}
    class_weight.update({classes.index(l): float(w) for l, w in zip(present, weights)})

    model, base = build_model(args.backbone, len(classes), args.augment)
    path = c.MODELS / f"{args.name}.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True)

    def fit(learning_rate, epochs):
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2)
        return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                         class_weight=class_weight, callbacks=[checkpoint, stop])

    mlflow.set_tracking_uri(f"sqlite:///{(c.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("plant-disease")
    with mlflow.start_run(run_name=args.name):
        mlflow.log_params(vars(args))
        histories = [fit(1e-3, args.epochs)]             # 1) train the new layer
        if args.finetune:
            unfreeze_top(base)
            histories.append(fit(1e-5, args.finetune_epochs))  # 2) fine-tune gently

        step = 0
        for history in histories:
            for values in zip(*history.history.values()):
                mlflow.log_metrics(dict(zip(history.history.keys(), map(float, values))), step=step)
                step += 1

        best = tf.keras.models.load_model(path)
        # Only validation scores here. Test sets are kept for the final evaluation.
        for split_name in ("val", "field_val"):
            result = score(best, split_name, classes)
            mlflow.log_metrics({f"{split_name}_{k}": v for k, v in result["metrics"].items()})
            print(split_name, result["metrics"])
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
