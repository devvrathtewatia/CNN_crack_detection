
from collections import defaultdict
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
    classification_report,
    confusion_matrix,
    f1_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "Metal Surface Defects Data"
TEST_DIR = DATA_DIR / "test"

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "metal_defect_cnn_bn09.keras"
)

OUTPUT_DIR = PROJECT_DIR / "outputs"

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR / "test_confusion_matrix.png"
)

PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "test_evaluation_report.txt"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

EXPECTED_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]

IMAGE_EXTENSIONS = {
    ".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"
}

AUTOTUNE = tf.data.AUTOTUNE


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

def load_test_data():
    """Load the test set in deterministic file order."""

    if not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Test directory not found: {TEST_DIR.resolve()}"
        )

    dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Capture metadata before transforming the dataset.
    class_names = dataset.class_names
    file_paths = list(dataset.file_paths)

    if class_names != sorted(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected test class mapping: {class_names}"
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
# 3. FIND EXACT DUPLICATE IMAGES
# ============================================================

def find_duplicate_groups(file_paths):
    """
    Group files containing identical decoded grayscale pixels.

    This does not modify or delete any dataset files.
    """

    image_groups = defaultdict(list)

    for index, file_path in enumerate(file_paths):
        with Image.open(file_path) as image:
            grayscale = image.convert("L")
            pixel_data = grayscale.tobytes()

            key = (
                grayscale.size,
                sha256(pixel_data).hexdigest(),
            )

        image_groups[key].append(index)

    duplicate_groups = [
        indices
        for indices in image_groups.values()
        if len(indices) > 1
    ]

    # Keep one representative of each exact-pixel group
    # for a supplementary, duplicate-adjusted metric.
    unique_indices = [
        indices[0]
        for indices in image_groups.values()
    ]

    return duplicate_groups, unique_indices


# ============================================================
# 4. LOAD MODEL AND MAKE PREDICTIONS
# ============================================================

def evaluate_model():
    """Evaluate the selected checkpoint on the untouched test set."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.resolve()}"
        )

    print("=" * 65)
    print("FINAL TEST-SET EVALUATION")
    print("=" * 65)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    print(f"Model: {MODEL_PATH.resolve()}")
    print(f"Parameters: {model.count_params():,}")

    test_ds, class_names, file_paths = load_test_data()

    print("\nClass mapping:")

    for index, class_name in enumerate(class_names):
        print(f"{index}: {class_name}")

    # Collect true labels in the same deterministic order
    # used by the directory loader.
    true_labels = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    # Use the saved model in inference mode.
    probabilities = model.predict(
        test_ds,
        verbose=1,
    )

    predicted_labels = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    if not (
        len(file_paths)
        == len(true_labels)
        == len(predicted_labels)
    ):
        raise RuntimeError(
            "Image paths, labels, and predictions have "
            "different lengths."
        )

    # --------------------------------------------------------
    # Basic test metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        true_labels,
        predicted_labels,
    )

    balanced_accuracy = balanced_accuracy_score(
        true_labels,
        predicted_labels,
    )

    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=np.arange(len(class_names)),
        average="macro",
        zero_division=0,
    )

    print("\nOVERALL TEST RESULTS")
    print(f"Test images: {len(true_labels)}")
    print(
        f"Correct predictions: "
        f"{int(np.sum(true_labels == predicted_labels))}"
    )
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Mean confidence: {confidence.mean():.4f}")

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=np.arange(len(class_names)),
    )

    print("CONFUSION MATRIX")
    print("Rows = actual class; columns = predicted class")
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
    ax.set_ylabel("Actual class")
    ax.set_title("Final Test Confusion Matrix")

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

    # --------------------------------------------------------
    # Duplicate-image audit
    # --------------------------------------------------------

    duplicate_groups, unique_indices = find_duplicate_groups(
        file_paths
    )

    print("\nTEST SET DUPLICATE AUDIT")
    print(f"Unique pixel-identical groups: {len(duplicate_groups)}")

    for indices in duplicate_groups:
        print("Duplicate group:")

        for index in indices:
            print(f"  {file_paths[index]}")

    unique_indices = np.asarray(
        unique_indices,
        dtype=int,
    )

    unique_accuracy = accuracy_score(
        true_labels[unique_indices],
        predicted_labels[unique_indices],
    )

    print(
        f"Unique-image accuracy (supplementary): "
        f"{unique_accuracy:.4f} "
        f"({len(unique_indices)} unique images)"
    )

    # --------------------------------------------------------
    # Save per-image predictions
    # --------------------------------------------------------

    duplicate_members = {
        index
        for group in duplicate_groups
        for index in group
    }

    with PREDICTIONS_PATH.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "true_class",
            "predicted_class",
            "confidence",
            "correct",
            "part_of_duplicate_group",
        ])

        for index, path in enumerate(file_paths):
            true_index = int(true_labels[index])
            predicted_index = int(predicted_labels[index])

            writer.writerow([
                path,
                class_names[true_index],
                class_names[predicted_index],
                f"{confidence[index]:.6f}",
                true_index == predicted_index,
                index in duplicate_members,
            ])

    # --------------------------------------------------------
    # Save a reproducible text report
    # --------------------------------------------------------

    report_lines = [
        "METAL SURFACE DEFECT CLASSIFICATION",
        "FINAL TEST-SET EVALUATION",
        "",
        f"Checkpoint: {MODEL_PATH}",
        f"Test images: {len(true_labels)}",
        f"Unique images: {len(unique_indices)}",
        f"Accuracy: {accuracy:.6f}",
        f"Balanced accuracy: {balanced_accuracy:.6f}",
        f"Macro F1-score: {macro_f1:.6f}",
        f"Mean confidence: {confidence.mean():.6f}",
        f"Unique-image accuracy: {unique_accuracy:.6f}",
        "",
        "Classification report:",
        report,
        "Confusion matrix:",
        str(matrix),
    ]

    REPORT_PATH.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nSAVED OUTPUTS")
    print(f"Confusion matrix: {CONFUSION_MATRIX_PATH.resolve()}")
    print(f"Predictions CSV: {PREDICTIONS_PATH.resolve()}")
    print(f"Text report: {REPORT_PATH.resolve()}")

    print("\nThis evaluation did not retrain the model.")
    print("Use the test results for final reporting, not further tuning.")
    print("=" * 65)


if __name__ == "__main__":
    evaluate_model()
