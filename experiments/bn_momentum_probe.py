"""Train fresh CNNs to compare BN momentum 0.99 and 0.90."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Metal Surface Defects Data"
OUT = ROOT / "outputs" / "bn_probe"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 12
SEED = 42
MOMENTA = (0.99, 0.90)
CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted", "Rolled", "Scratches"]


def load_split(name, *, shuffle, batch_size=BATCH_SIZE):
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA / name, labels="inferred", label_mode="int", color_mode="rgb",
        image_size=IMAGE_SIZE, batch_size=batch_size, shuffle=shuffle,
        seed=SEED if shuffle else None,
    )
    if ds.class_names != sorted(CLASSES):
        raise ValueError(f"Unexpected class order: {ds.class_names}")
    return ds.map(lambda x, y: (tf.image.rgb_to_grayscale(x), y)).prefetch(tf.data.AUTOTUNE)


def build_model(momentum):
    """Same layer layout as train.py, parameterized by BN momentum."""
    layers = tf.keras.layers
    inputs = tf.keras.Input((*IMAGE_SIZE, 1), name="grayscale_image")
    x = layers.Rescaling(1 / 255.0, name="normalize_pixels")(inputs)
    for block, (filters, dropout) in enumerate(((32, .10), (64, .15), (128, .20)), 1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{block}_conv1")(x)
        x = layers.BatchNormalization(momentum=momentum, name=f"block{block}_bn1")(x)
        x = layers.Activation("relu", name=f"block{block}_relu1")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{block}_conv2")(x)
        x = layers.BatchNormalization(momentum=momentum, name=f"block{block}_bn2")(x)
        x = layers.Activation("relu", name=f"block{block}_relu2")(x)
        x = layers.MaxPooling2D(2, name=f"block{block}_pool")(x)
        x = layers.Dropout(dropout, name=f"block{block}_dropout")(x)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(128, use_bias=False, name="dense_features")(x)
    x = layers.BatchNormalization(momentum=momentum, name="dense_bn")(x)
    x = layers.Activation("relu", name="dense_relu")(x)
    x = layers.Dropout(.40, name="dense_dropout")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="class_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name=f"metal_defect_cnn_bn{momentum:.2f}")


def first_bn_mean_relative_difference(model, validation_ds):
    bn = model.get_layer("block1_bn1")
    probe = tf.keras.Model(model.input, bn.input)
    total = None
    count = 0
    for images, _ in validation_ds:
        values = probe(images, training=False).numpy().astype(np.float64)
        batch_sum = values.sum(axis=(0, 1, 2))
        total = batch_sum if total is None else total + batch_sum
        count += values.shape[0] * values.shape[1] * values.shape[2]
    observed_mean = total / count
    stored_mean = bn.moving_mean.numpy().astype(np.float64)
    return np.linalg.norm(stored_mean - observed_mean) / max(np.linalg.norm(observed_mean), 1e-12)


def early_stopping_epochs(losses, patience=6):
    best_loss = float("inf")
    best_epoch = stop_epoch = 0
    wait = 0
    for epoch, loss in enumerate(losses, 1):
        if loss < best_loss:
            best_loss, best_epoch, wait = loss, epoch, 0
        else:
            wait += 1
            if wait >= patience:
                stop_epoch = epoch
                break
    return stop_epoch or len(losses), best_epoch


class EpochRecorder(tf.keras.callbacks.Callback):
    def __init__(self, momentum, train_eval_ds, valid_ds):
        super().__init__()
        self.momentum = momentum
        self.train_eval_ds = train_eval_ds
        self.valid_ds = valid_ds
        self.rows = []

    def on_epoch_end(self, epoch, logs=None):
        train_loss, train_accuracy = self.model.evaluate(self.train_eval_ds, verbose=0)
        val_loss, val_accuracy = self.model.evaluate(self.valid_ds, verbose=0)
        rel_mean = first_bn_mean_relative_difference(self.model, self.valid_ds)
        row = {
            "momentum": self.momentum, "epoch": epoch + 1,
            "train_accuracy": float(train_accuracy),
            "val_accuracy": float(val_accuracy),
            "val_loss": float(val_loss),
            "block1_bn1_mean_relative_difference": float(rel_mean),
        }
        self.rows.append(row)
        print(
            f"  epoch {epoch + 1:02d}: train_acc={train_accuracy:.4f} "
            f"val_acc={val_accuracy:.4f} val_loss={val_loss:.4f} "
            f"bn1_mean_rel={rel_mean:.4f}"
        )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_eval_ds = load_split("train", shuffle=False)
    valid_ds = load_split("valid", shuffle=False, batch_size=72)
    rows = []

    for momentum in MOMENTA:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        train_ds = load_split("train", shuffle=True)
        model = build_model(momentum)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        recorder = EpochRecorder(momentum, train_eval_ds, valid_ds)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=.5, patience=3,
            min_lr=1e-6, verbose=0,
        )
        print(f"Training BN momentum={momentum:.2f}")
        model.fit(
            train_ds, validation_data=valid_ds, epochs=EPOCHS,
            callbacks=[recorder, reduce_lr], shuffle=False, verbose=0,
        )
        rows.extend(recorder.rows)

    with (OUT / "momentum_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = (
        ("train_accuracy", "Train accuracy (inference mode)"),
        ("val_accuracy", "Validation accuracy"),
        ("block1_bn1_mean_relative_difference", "BN1 mean relative difference"),
    )
    for ax, (metric, title) in zip(axes, metrics):
        for momentum in MOMENTA:
            selected = [r for r in rows if r["momentum"] == momentum]
            ax.plot([r["epoch"] for r in selected], [r[metric] for r in selected], marker="o", label=f"momentum={momentum:.2f}")
        ax.set(title=title, xlabel="Epoch")
        ax.grid(True, alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "momentum_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\nEarly-stopping simulation (train.py patience=6, monitor=val_loss):")
    for momentum in MOMENTA:
        losses = [r["val_loss"] for r in rows if r["momentum"] == momentum]
        stop_epoch, restore_epoch = early_stopping_epochs(losses)
        print(f"  momentum={momentum:.2f}: stop after epoch {stop_epoch}; restore epoch {restore_epoch}")
    print(f"Results: {OUT}")


if __name__ == "__main__":
    main()
