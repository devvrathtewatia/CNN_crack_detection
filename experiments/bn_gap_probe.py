"""Compare BN and Dropout modes on NEU splits.

Only block1_bn1 is a clean stored-vs-observed comparison: later-layer
inputs depend on upstream BN layers running with inference statistics.
"""

from pathlib import Path
import csv

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Metal Surface Defects Data"
OUT = ROOT / "outputs" / "bn_probe"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 72
SEED = 42
CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted", "Rolled", "Scratches"]
CHECKPOINTS = {
    "baseline": ROOT / "models" / "metal_defect_cnn_baseline.keras",
    "bn09": ROOT / "models" / "metal_defect_cnn_bn09.keras",
}


def load_split(name):
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA / name, labels="inferred", label_mode="int", color_mode="rgb",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False,
    )
    if ds.class_names != sorted(CLASSES):
        raise ValueError(f"Unexpected class order: {ds.class_names}")
    ds = ds.map(lambda x, y: (tf.image.rgb_to_grayscale(x), y))
    return ds.prefetch(tf.data.AUTOTUNE)


def clone(model):
    copy = tf.keras.models.clone_model(model)
    copy.set_weights(model.get_weights())
    return copy


def accuracy(model, ds, condition):
    correct = total = 0
    for images, labels in ds:
        pred = tf.argmax(model(images, training=condition != "A_inference"), axis=1, output_type=labels.dtype)
        correct += int(tf.reduce_sum(tf.cast(pred == labels, tf.int32)))
        total += int(tf.size(labels))
    return correct / total, total


def bn_statistics(model, ds):
    layers = [x for x in model.layers if isinstance(x, tf.keras.layers.BatchNormalization)]
    probe = tf.keras.Model(model.input, [x.input for x in layers])
    sums = [None] * len(layers)
    squares = [None] * len(layers)
    counts = [0] * len(layers)
    for images, _ in ds:
        inputs = probe(images, training=False)
        for i, value in enumerate(inputs):
            a = value.numpy().astype(np.float64)
            axes = tuple(range(a.ndim - 1))
            n = int(np.prod([a.shape[k] for k in axes]))
            batch_sum = a.sum(axis=axes)
            batch_sq = np.square(a).sum(axis=axes)
            sums[i] = batch_sum if sums[i] is None else sums[i] + batch_sum
            squares[i] = batch_sq if squares[i] is None else squares[i] + batch_sq
            counts[i] += n
    rows = []
    for layer, total, sq, n in zip(layers, sums, squares, counts):
        mean = total / n
        var = np.maximum(sq / n - np.square(mean), 0)
        stored_mean = layer.moving_mean.numpy().astype(np.float64)
        stored_var = layer.moving_variance.numpy().astype(np.float64)
        mean_rel = np.linalg.norm(stored_mean - mean) / max(np.linalg.norm(mean), 1e-12)
        var_rel = np.linalg.norm(stored_var - var) / max(np.linalg.norm(var), 1e-12)
        rows.append((layer.name, stored_mean, stored_var, mean, var, mean_rel, var_rel))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ("A_inference", "B_batch_BN_dropout_off", "C_inference_BN_dropout_on")
    results = []
    bn_rows = []
    tf.keras.utils.set_random_seed(SEED)

    for name, path in CHECKPOINTS.items():
        source = tf.keras.models.load_model(path, compile=False)
        for split in ("valid", "test"):
            ds = load_split(split)
            for condition in modes:
                tf.keras.utils.set_random_seed(SEED)
                model = clone(source)
                if condition == "B_batch_BN_dropout_off":
                    for layer in model.layers:
                        if isinstance(layer, tf.keras.layers.Dropout):
                            layer.rate = 0.0
                elif condition == "C_inference_BN_dropout_on":
                    for layer in model.layers:
                        if isinstance(layer, tf.keras.layers.BatchNormalization):
                            layer.trainable = False
                score, count = accuracy(model, ds, condition)
                results.append((name, split, condition, count, score))
            tf.keras.utils.set_random_seed(SEED)
            # Full training=True activates both BN batch statistics and Dropout.
            correct = total = 0
            train_mode_model = clone(source)
            for images, labels in ds:
                pred = tf.argmax(train_mode_model(images, training=True), axis=1, output_type=labels.dtype)
                correct += int(tf.reduce_sum(tf.cast(pred == labels, tf.int32)))
                total += int(tf.size(labels))
            results.append((name, split, "D_full_training_mode", total, correct / total))
            if name == "baseline" and split == "valid":
                for layer_name, sm, sv, mean, var, mr, vr in bn_statistics(source, ds):
                    bn_rows.append((layer_name, sm, sv, mean, var, mr, vr))

    with (OUT / "mode_accuracy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint", "split", "condition", "images", "accuracy"])
        w.writerows(results)
    with (OUT / "bn_validation_stats.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "stored_moving_mean", "stored_moving_variance", "valid_input_mean", "valid_input_variance", "mean_relative_difference", "variance_relative_difference"])
        for row in bn_rows:
            layer, sm, sv, mean, var, mr, vr = row
            w.writerow([layer, np.array2string(sm, precision=6), np.array2string(sv, precision=6), np.array2string(mean, precision=6), np.array2string(var, precision=6), mr, vr])

    print("Full-split accuracies (seed=42, evaluation_batch_size=72)")
    for row in results:
        print(f"{row[0]:8s} {row[1]:5s} {row[2]:30s} {row[3]:4d} {row[4]:.4f}")
    print("\nBaseline BatchNorm statistics: stored vs validation inputs")
    first_bad = None
    for layer, sm, sv, mean, var, mr, vr in bn_rows:
        print(f"{layer}: moving_mean={sm}; moving_variance={sv}; input_mean={mean}; input_variance={var}; relative_difference(mean,var)=({mr:.4g},{vr:.4g})")
        if first_bad is None and max(mr, vr) >= 0.5:
            first_bad = layer
    print(f"First layer with relative mean/variance difference >= 0.5: {first_bad or 'none'}")
    print(f"Results written to {OUT}")


if __name__ == "__main__":
    main()
