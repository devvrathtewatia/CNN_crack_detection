
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Metal Surface Defects Data"

OUTPUT_DIR = PROJECT_DIR / "outputs"

FOLD_RESULTS_PATH = OUTPUT_DIR / "cross_validation_folds.csv"
OOF_PREDICTIONS_PATH = OUTPUT_DIR / "cross_validation_predictions.csv"
SUMMARY_PATH = OUTPUT_DIR / "cross_validation_summary.txt"
PLOT_PATH = OUTPUT_DIR / "cross_validation_scores.png"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
MAX_EPOCHS = 30

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 10

BN_MOMENTUM = 0.90
AUTOTUNE = tf.data.AUTOTUNE

CLASS_NAMES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

IMAGE_EXTENSIONS = {
    ".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"
}


# ============================================================
# 2. DISCOVER ALL IMAGES
# ============================================================

def discover_images():
    """Collect images across the original train/valid/test folders."""

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR.resolve()}"
        )

    paths = sorted(
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.parent.name in CLASS_TO_INDEX
        and path.parent.parent.name in {"train", "valid", "test"}
    )

    labels = np.asarray(
        [CLASS_TO_INDEX[path.parent.name] for path in paths],
        dtype=np.int32,
    )

    if len(paths) != 1800:
        raise ValueError(
            f"Expected 1800 images, found {len(paths)}."
        )

    counts = Counter(labels.tolist())

    print("=" * 70)
    print("STRATIFIED GROUPED FIVE-FOLD CROSS-VALIDATION")
    print("=" * 70)

    print(f"Total images: {len(paths)}")
    print("\nImages per class:")

    for class_name, class_index in CLASS_TO_INDEX.items():
        count = counts[class_index]
        print(f"{class_name:12s}: {count}")

        if count != 300:
            raise ValueError(
                f"Expected 300 images for {class_name}, found {count}."
            )

    return paths, labels


# ============================================================
# 3. GROUP EXACT DUPLICATES
# ============================================================

def build_duplicate_groups(paths, labels):
    """
    Assign identical grayscale images to the same group.

    StratifiedGroupKFold will keep each duplicate group together,
    preventing identical images from appearing in both the
    training and evaluation partitions of a fold.
    """

    hashes_to_group = {}
    group_members = defaultdict(list)
    groups = []

    for index, path in enumerate(paths):
        try:
            with Image.open(path) as image:
                image = image.convert("L")
                pixel_bytes = image.tobytes()
                size = image.size
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Unable to read image: {path}"
            ) from error

        image_hash = (
            size,
            sha256(pixel_bytes).hexdigest(),
        )

        if image_hash not in hashes_to_group:
            hashes_to_group[image_hash] = len(hashes_to_group)

        group_id = hashes_to_group[image_hash]

        groups.append(group_id)
        group_members[group_id].append(index)

    groups = np.asarray(groups, dtype=np.int32)

    duplicate_groups = [
        indices
        for indices in group_members.values()
        if len(indices) > 1
    ]

    print("\nExact duplicate audit:")
    print(f"Duplicate groups: {len(duplicate_groups)}")

    for indices in duplicate_groups:
        duplicate_labels = set(labels[indices].tolist())

        print("Duplicate files:")
        for index in indices:
            print(f"  {paths[index]}")

        if len(duplicate_labels) != 1:
            raise ValueError(
                "Identical images have conflicting class labels. "
                "Resolve this before CV."
            )

    return groups


# ============================================================
# 4. TENSORFLOW DATA PIPELINE
# ============================================================

def decode_and_resize(path, label):
    """Decode an image and reproduce the training preprocessing."""

    image_bytes = tf.io.read_file(path)

    # Three-channel decoding avoids the BMP single-channel
    # decoder issue encountered in this environment.
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )

    image.set_shape([None, None, 3])

    image = tf.image.rgb_to_grayscale(image)

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear",
        antialias=False,
    )

    # Pixel values remain in [0, 255].
    # Normalization is performed inside the CNN.
    return tf.cast(image, tf.float32), label


def make_dataset(paths, labels, indices, shuffle=False, seed=SEED):
    """Create a dataset for a particular fold partition."""

    selected_paths = np.asarray(
        [str(paths[index]) for index in indices],
        dtype=str,
    )

    selected_labels = labels[indices]

    dataset = tf.data.Dataset.from_tensor_slices(
        (selected_paths, selected_labels)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(indices),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        decode_and_resize,
        num_parallel_calls=AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(AUTOTUNE)


# ============================================================
# 5. CNN ARCHITECTURE
# ============================================================

def build_model(num_classes):
    """Recreate the CNN used in the BN momentum 0.90 experiment."""

    layers = tf.keras.layers

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 1),
        name="grayscale_image",
    )

    x = layers.Rescaling(
        1.0 / 255.0,
        name="normalize_pixels",
    )(inputs)

    for block_index, (filters, dropout_rate) in enumerate(
        [(32, 0.10), (64, 0.15), (128, 0.20)],
        start=1,
    ):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"block{block_index}_conv1",
        )(x)

        x = layers.BatchNormalization(
            momentum=BN_MOMENTUM,
            name=f"block{block_index}_bn1",
        )(x)

        x = layers.Activation(
            "relu",
            name=f"block{block_index}_relu1",
        )(x)

        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"block{block_index}_conv2",
        )(x)

        x = layers.BatchNormalization(
            momentum=BN_MOMENTUM,
            name=f"block{block_index}_bn2",
        )(x)

        x = layers.Activation(
            "relu",
            name=f"block{block_index}_relu2",
        )(x)

        x = layers.MaxPooling2D(
            pool_size=2,
            name=f"block{block_index}_pool",
        )(x)

        x = layers.Dropout(
            dropout_rate,
            name=f"block{block_index}_dropout",
        )(x)

    x = layers.GlobalAveragePooling2D(
        name="global_average_pool",
    )(x)

    x = layers.Dense(
        128,
        use_bias=False,
        name="dense_features",
    )(x)

    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM,
        name="dense_bn",
    )(x)

    x = layers.Activation(
        "relu",
        name="dense_relu",
    )(x)

    x = layers.Dropout(
        0.40,
        name="dense_dropout",
    )(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="class_probabilities",
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="metal_defect_cnn_bn09",
    )


# ============================================================
# 6. SAVE CROSS-VALIDATION RESULTS
# ============================================================

def save_fold_results(results):
    """Save completed fold metrics, including partial progress."""

    fields = [
        "fold",
        "train_images",
        "inner_validation_images",
        "evaluation_images",
        "best_epoch",
        "best_inner_validation_loss",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    with FOLD_RESULTS_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def save_oof_predictions(rows):
    """Save predictions for each image when it is held out."""

    fields = [
        "fold",
        "image_path",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
    ]

    with OOF_PREDICTIONS_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(results):
    """Report fold metrics and mean plus sample standard deviation."""

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    lines = [
        "STRATIFIED GROUPED FIVE-FOLD CROSS-VALIDATION",
        "",
        f"Images: 1800",
        f"Outer folds: {OUTER_FOLDS}",
        "Inner validation: 1/10 of each outer training partition",
        "Duplicate handling: exact pixel duplicates grouped",
        f"BatchNormalization momentum: {BN_MOMENTUM}",
        "",
        "PER-FOLD RESULTS",
    ]

    for row in results:
        lines.append(
            f"Fold {row['fold']}: "
            f"accuracy={row['accuracy']:.4f}, "
            f"balanced_accuracy={row['balanced_accuracy']:.4f}, "
            f"macro_f1={row['macro_f1']:.4f}, "
            f"best_epoch={row['best_epoch']}"
        )

    lines.append("")
    lines.append("MEAN ± SAMPLE STANDARD DEVIATION")

    for metric in metric_names:
        values = np.asarray(
            [row[metric] for row in results],
            dtype=np.float64,
        )

        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))

        lines.append(
            f"{metric}: {mean:.4f} ± {std:.4f}"
        )

    lines.extend([
        "",
        "Methodological note:",
        "This cross-validation uses all 1800 images, including images",
        "from the original train, validation, and test folders.",
        "Fold scores are cross-validated estimates, not an independent",
        "external test. Exact duplicates are kept within one fold.",
    ])

    text = "\n".join(lines)
    SUMMARY_PATH.write_text(text + "\n", encoding="utf-8")

    print("\n" + text)
    print(f"\nSummary saved: {SUMMARY_PATH.resolve()}")


def save_fold_plot(results):
    """Plot accuracy and macro F1 across the five folds."""

    fold_numbers = [row["fold"] for row in results]
    accuracy = [row["accuracy"] for row in results]
    macro_f1 = [row["macro_f1"] for row in results]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        fold_numbers,
        accuracy,
        marker="o",
        label="Accuracy",
    )

    ax.plot(
        fold_numbers,
        macro_f1,
        marker="s",
        label="Macro F1",
    )

    ax.set_xticks(fold_numbers)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Score")
    ax.set_title("Five-Fold Cross-Validation Results")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Fold score plot saved: {PLOT_PATH.resolve()}")


# ============================================================
# 7. FIVE-FOLD CROSS-VALIDATION
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    paths, labels = discover_images()
    groups = build_duplicate_groups(paths, labels)

    splitter = StratifiedGroupKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    fold_results = []
    oof_rows = []

    # Every image is evaluated exactly once, in its outer fold.
    for fold, (outer_train_idx, outer_eval_idx) in enumerate(
        splitter.split(
            np.zeros(len(labels)),
            labels,
            groups,
        ),
        start=1,
    ):
        print("\n" + "=" * 70)
        print(f"OUTER FOLD {fold}/{OUTER_FOLDS}")
        print("=" * 70)

        # Split the outer training partition again so early stopping
        # does not use the outer fold's evaluation images.
        inner_splitter = StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED + fold,
        )

        inner_train_rel, inner_val_rel = next(
            inner_splitter.split(
                np.zeros(len(outer_train_idx)),
                labels[outer_train_idx],
                groups[outer_train_idx],
            )
        )

        inner_train_idx = outer_train_idx[inner_train_rel]
        inner_val_idx = outer_train_idx[inner_val_rel]

        outer_train_groups = set(groups[outer_train_idx])
        outer_eval_groups = set(groups[outer_eval_idx])

        if outer_train_groups & outer_eval_groups:
            raise RuntimeError(
                "Duplicate group leakage detected across outer fold."
            )

        inner_train_groups = set(groups[inner_train_idx])
        inner_val_groups = set(groups[inner_val_idx])

        if inner_train_groups & inner_val_groups:
            raise RuntimeError(
                "Duplicate group leakage detected in inner split."
            )

        print(f"Inner training images: {len(inner_train_idx)}")
        print(f"Inner validation images: {len(inner_val_idx)}")
        print(f"Outer evaluation images: {len(outer_eval_idx)}")

        print("\nEvaluation images per class:")

        eval_counts = Counter(labels[outer_eval_idx].tolist())

        for class_index, class_name in enumerate(CLASS_NAMES):
            print(
                f"{class_name:12s}: "
                f"{eval_counts[class_index]:4d}"
            )

        train_ds = make_dataset(
            paths,
            labels,
            inner_train_idx,
            shuffle=True,
            seed=SEED + fold,
        )

        inner_val_ds = make_dataset(
            paths,
            labels,
            inner_val_idx,
            shuffle=False,
        )

        outer_eval_ds = make_dataset(
            paths,
            labels,
            outer_eval_idx,
            shuffle=False,
        )

        # Reinitialize the model and random seed for each fold.
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + fold)

        model = build_model(
            num_classes=len(CLASS_NAMES),
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=1e-3,
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=6,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        print("\nTraining fold model...")

        history = model.fit(
            train_ds,
            validation_data=inner_val_ds,
            epochs=MAX_EPOCHS,
            callbacks=callbacks,
            shuffle=False,
            verbose=2,
        )

        # EarlyStopping restores weights from the best inner-validation
        # epoch. The outer evaluation fold has not affected training.
        inner_losses = history.history["val_loss"]

        best_index = int(np.argmin(inner_losses))
        best_epoch = best_index + 1
        best_inner_loss = float(inner_losses[best_index])

        print("\nEvaluating outer fold...")

        true_labels = labels[outer_eval_idx]

        probabilities = model.predict(
            outer_eval_ds,
            verbose=0,
        )

        predicted_labels = np.argmax(probabilities, axis=1)
        confidence = np.max(probabilities, axis=1)

        if len(predicted_labels) != len(outer_eval_idx):
            raise RuntimeError(
                "Outer evaluation prediction count is incorrect."
            )

        accuracy = float(
            accuracy_score(true_labels, predicted_labels)
        )

        balanced_accuracy = float(
            balanced_accuracy_score(
                true_labels,
                predicted_labels,
            )
        )

        macro_f1 = float(
            f1_score(
                true_labels,
                predicted_labels,
                labels=np.arange(len(CLASS_NAMES)),
                average="macro",
                zero_division=0,
            )
        )

        result = {
            "fold": fold,
            "train_images": int(len(inner_train_idx)),
            "inner_validation_images": int(len(inner_val_idx)),
            "evaluation_images": int(len(outer_eval_idx)),
            "best_epoch": int(best_epoch),
            "best_inner_validation_loss": best_inner_loss,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
        }

        fold_results.append(result)

        print("\nFold result:")
        print(f"Best epoch: {best_epoch}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        # Save out-of-fold predictions.
        for position, dataset_index in enumerate(outer_eval_idx):
            true_index = int(true_labels[position])
            pred_index = int(predicted_labels[position])

            oof_rows.append({
                "fold": fold,
                "image_path": str(paths[dataset_index]),
                "true_class": CLASS_NAMES[true_index],
                "predicted_class": CLASS_NAMES[pred_index],
                "confidence": f"{confidence[position]:.6f}",
                "correct": true_index == pred_index,
            })

        # Preserve progress if the run is interrupted.
        save_fold_results(fold_results)
        save_oof_predictions(oof_rows)

        del model, train_ds, inner_val_ds, outer_eval_ds

    # --------------------------------------------------------
    # Aggregate all five folds
    # --------------------------------------------------------

    save_summary(fold_results)
    save_fold_plot(fold_results)

    all_oof_true = np.asarray([
        CLASS_TO_INDEX[row["true_class"]]
        for row in oof_rows
    ])

    all_oof_pred = np.asarray([
        CLASS_TO_INDEX[row["predicted_class"]]
        for row in oof_rows
    ])

    pooled_accuracy = float(
        accuracy_score(all_oof_true, all_oof_pred)
    )

    pooled_macro_f1 = float(
        f1_score(
            all_oof_true,
            all_oof_pred,
            labels=np.arange(len(CLASS_NAMES)),
            average="macro",
            zero_division=0,
        )
    )

    print("\nPooled out-of-fold metrics:")
    print(f"OOF images: {len(oof_rows)}")
    print(f"Pooled accuracy: {pooled_accuracy:.4f}")
    print(f"Pooled macro F1: {pooled_macro_f1:.4f}")

    if len(oof_rows) != len(paths):
        raise RuntimeError(
            "Each dataset image should receive exactly one "
            "out-of-fold prediction."
        )

    print("\nCross-validation completed.")
    print(f"Fold metrics: {FOLD_RESULTS_PATH.resolve()}")
    print(f"OOF predictions: {OOF_PREDICTIONS_PATH.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
