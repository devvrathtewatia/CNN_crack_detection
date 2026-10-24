
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "Metal Surface Defects Data"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

SOURCE_MODEL = MODEL_DIR / "metal_defect_cnn_baseline.keras"
CALIBRATED_MODEL = MODEL_DIR / "metal_defect_cnn_bn_calibrated.keras"

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR / "bn_calibration_confusion_matrix.png"
)

PREDICTIONS_PATH = OUTPUT_DIR / "bn_calibration_predictions.csv"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

BN_CALIBRATION_MOMENTUM = 0.90

EXPECTED_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]

AUTOTUNE = tf.data.AUTOTUNE


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_split(split_name, shuffle=False):
    """Load an existing split with the original class mapping."""

    split_dir = DATA_DIR / split_name

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset split not found: {split_dir.resolve()}"
        )

    dataset = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED if shuffle else None,
    )

    # Capture metadata before applying dataset transformations.
    class_names = dataset.class_names
    file_paths = list(dataset.file_paths)

    if class_names != sorted(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected class mapping: {class_names}"
        )

    def to_grayscale(images, labels):
        return tf.image.rgb_to_grayscale(images), labels

    dataset = dataset.map(
        to_grayscale,
        num_parallel_calls=AUTOTUNE,
    )

    dataset = dataset.prefetch(AUTOTUNE)

    return dataset, class_names, file_paths


# ============================================================
# 3. COLLECT PREDICTIONS
# ============================================================

def collect_predictions(model, dataset):
    """Collect labels and predictions in deterministic dataset order."""

    true_labels = np.concatenate([
        labels.numpy()
        for _, labels in dataset
    ])

    probabilities = model.predict(
        dataset,
        verbose=0,
    )

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    return true_labels, probabilities, predictions, confidence


def print_distribution(predictions, class_names):
    """Report how many samples are assigned to each class."""

    counts = np.bincount(
        predictions,
        minlength=len(class_names),
    )

    for index, class_name in enumerate(class_names):
        print(f"{class_name:12s}: {counts[index]:4d}")


# ============================================================
# 4. CALIBRATE MOVING STATISTICS
# ============================================================

def calibrate_batch_norm(model, training_dataset):
    """
    Update BatchNormalization moving statistics only.

    Dropout rates are temporarily set to zero so that calibration
    does not inject dropout noise into downstream statistics.

    Convolutional and dense trainable weights are not optimized.
    """

    batch_norm_layers = [
        layer
        for layer in model.layers
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization,
        )
    ]

    dropout_layers = [
        layer
        for layer in model.layers
        if isinstance(
            layer,
            tf.keras.layers.Dropout,
        )
    ]

    if not batch_norm_layers:
        raise RuntimeError(
            "No BatchNormalization layers were found."
        )

    original_momenta = {
        layer.name: layer.momentum
        for layer in batch_norm_layers
    }

    original_dropout_rates = {
        layer.name: layer.rate
        for layer in dropout_layers
    }

    # Establish a stable, representative update over the shuffled
    # training set while preserving all trainable model weights.
    for layer in batch_norm_layers:
        layer.momentum = BN_CALIBRATION_MOMENTUM

    for layer in dropout_layers:
        layer.rate = 0.0

    batches_seen = 0
    images_seen = 0

    try:
        for images, _ in training_dataset:
            # training=True updates BN moving statistics.
            # Dropout is disabled by setting its rate to zero.
            model(images, training=True)

            batches_seen += 1
            images_seen += int(images.shape[0])

    finally:
        # Restore the model's original layer configuration.
        for layer in batch_norm_layers:
            layer.momentum = original_momenta[layer.name]

        for layer in dropout_layers:
            layer.rate = original_dropout_rates[layer.name]

    print(f"Calibration batches: {batches_seen}")
    print(f"Calibration images: {images_seen}")
    print(
        f"BatchNormalization momentum during calibration: "
        f"{BN_CALIBRATION_MOMENTUM}"
    )
    print("Dropout disabled during calibration: Yes")

    return batches_seen, images_seen


# ============================================================
# 5. VALIDATION REPORT AND SAVED ARTIFACTS
# ============================================================

def save_validation_results(
    class_names,
    file_paths,
    true_labels,
    baseline_predictions,
    calibrated_predictions,
    calibrated_confidence,
):
    """Save calibrated-model metrics and per-image comparisons."""

    accuracy = accuracy_score(
        true_labels,
        calibrated_predictions,
    )

    print("\nCalibrated validation accuracy:")
    print(f"{accuracy:.4f}")

    print("\nCalibrated classification report:")
    print(
        classification_report(
            true_labels,
            calibrated_predictions,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            digits=3,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        true_labels,
        calibrated_predictions,
        labels=np.arange(len(class_names)),
    )

    print("Calibrated confusion matrix (rows=true, columns=predicted):")
    print(matrix)

    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of images")

    positions = np.arange(len(class_names))
    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Validation After BatchNormalization Calibration")

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]

            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    with PREDICTIONS_PATH.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "true_class",
            "baseline_prediction",
            "calibrated_prediction",
            "calibrated_confidence",
            "calibrated_correct",
        ])

        for index, path in enumerate(file_paths):
            true_index = int(true_labels[index])
            baseline_index = int(baseline_predictions[index])
            calibrated_index = int(calibrated_predictions[index])

            writer.writerow([
                path,
                class_names[true_index],
                class_names[baseline_index],
                class_names[calibrated_index],
                f"{calibrated_confidence[index]:.6f}",
                true_index == calibrated_index,
            ])

    print(f"\nConfusion matrix: {CONFUSION_MATRIX_PATH.resolve()}")
    print(f"Prediction details: {PREDICTIONS_PATH.resolve()}")


# ============================================================
# 6. MAIN
# ============================================================

def main():
    tf.keras.utils.set_random_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(
            f"Source checkpoint not found: {SOURCE_MODEL.resolve()}"
        )

    print("=" * 65)
    print("BATCHNORMALIZATION CALIBRATION EXPERIMENT")
    print("=" * 65)

    model = tf.keras.models.load_model(
        SOURCE_MODEL,
        compile=False,
    )

    print(f"Source checkpoint: {SOURCE_MODEL.resolve()}")
    print(f"Parameters: {model.count_params():,}")

    # The training split is shuffled to avoid a class-ordered
    # calibration pass.
    training_dataset, training_classes, _ = load_split(
        "train",
        shuffle=True,
    )

    validation_dataset, validation_classes, validation_paths = (
        load_split("valid", shuffle=False)
    )

    if training_classes != validation_classes:
        raise ValueError(
            "Training and validation class mappings differ."
        )

    class_names = training_classes

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output count does not match the number of classes."
        )

    # Capture the baseline validation predictions first.
    print("\nEvaluating original checkpoint...")

    (
        true_labels,
        baseline_probabilities,
        baseline_predictions,
        baseline_confidence,
    ) = collect_predictions(
        model,
        validation_dataset,
    )

    baseline_accuracy = accuracy_score(
        true_labels,
        baseline_predictions,
    )

    print(f"Original validation accuracy: {baseline_accuracy:.4f}")
    print("Original predicted class distribution:")
    print_distribution(baseline_predictions, class_names)

    # Calibrate moving statistics in memory.
    print("\nCalibrating BatchNormalization statistics...")

    calibrate_batch_norm(
        model,
        training_dataset,
    )

    # Save under a new name; do not overwrite the original checkpoint.
    model.save(CALIBRATED_MODEL)

    print(f"\nCalibrated checkpoint saved: {CALIBRATED_MODEL.resolve()}")

    # Re-evaluate in normal inference mode.
    print("\nEvaluating calibrated checkpoint...")

    (
        calibrated_true_labels,
        calibrated_probabilities,
        calibrated_predictions,
        calibrated_confidence,
    ) = collect_predictions(
        model,
        validation_dataset,
    )

    if not np.array_equal(true_labels, calibrated_true_labels):
        raise RuntimeError(
            "Validation label order changed between evaluations."
        )

    calibrated_accuracy = accuracy_score(
        true_labels,
        calibrated_predictions,
    )

    print("\n" + "=" * 65)
    print("BEFORE VS AFTER")
    print("=" * 65)
    print(f"Original validation accuracy:   {baseline_accuracy:.4f}")
    print(f"Calibrated validation accuracy: {calibrated_accuracy:.4f}")
    print(f"Accuracy change:                "
          f"{calibrated_accuracy - baseline_accuracy:+.4f}")

    print("\nCalibrated predicted class distribution:")
    print_distribution(calibrated_predictions, class_names)

    save_validation_results(
        class_names=class_names,
        file_paths=validation_paths,
        true_labels=true_labels,
        baseline_predictions=baseline_predictions,
        calibrated_predictions=calibrated_predictions,
        calibrated_confidence=calibrated_confidence,
    )

    print("\nOriginal checkpoint preserved.")
    print("No gradient-based training was performed.")
    print("Test set remains untouched.")
    print("=" * 65)


if __name__ == "__main__":
    main()
