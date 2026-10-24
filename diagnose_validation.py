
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

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "metal_defect_cnn_baseline.keras"
)

OUTPUT_DIR = PROJECT_DIR / "outputs"

PLOT_PATH = (
    OUTPUT_DIR
    / "validation_diagnostic_confusion_matrix.png"
)

CSV_PATH = OUTPUT_DIR / "diagnostic_predictions.csv"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

SPLITS = ("train", "valid")


# ============================================================
# 2. LOAD A DATASET SPLIT
# ============================================================

def load_split(split_name):
    """Load one split in a deterministic file order."""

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
        shuffle=False,
    )

    class_names = dataset.class_names
    file_paths = list(dataset.file_paths)

    # The BMP decoder requires RGB or automatic channel detection.
    # Convert to one grayscale channel, just as during training.
    def to_grayscale(images, labels):
        return tf.image.rgb_to_grayscale(images), labels

    dataset = dataset.map(
        to_grayscale,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, class_names, file_paths


# ============================================================
# 3. PREDICT AND MEASURE PERFORMANCE
# ============================================================

def predict_split(model, dataset, file_paths):
    """Collect labels and run model inference on a complete split."""

    true_labels = np.concatenate([
        labels.numpy()
        for _, labels in dataset
    ])

    # model.predict uses inference behaviour for BatchNorm and Dropout.
    probabilities = model.predict(dataset, verbose=1)

    predicted_labels = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    if not (
        len(file_paths)
        == len(true_labels)
        == len(predicted_labels)
    ):
        raise ValueError(
            "Image paths, labels, and predictions have "
            "different lengths."
        )

    return {
        "true": true_labels,
        "predicted": predicted_labels,
        "confidence": confidence,
        "paths": file_paths,
        "probabilities": probabilities,
    }


def print_split_summary(split_name, results, class_names):
    """Print accuracy and predicted class counts."""

    true_labels = results["true"]
    predicted_labels = results["predicted"]

    accuracy = accuracy_score(
        true_labels,
        predicted_labels,
    )

    counts = np.bincount(
        predicted_labels,
        minlength=len(class_names),
    )

    print(f"\n--- {split_name.upper()} INFERENCE RESULTS ---")
    print(f"Images: {len(true_labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        "Mean maximum probability: "
        f"{results['confidence'].mean():.4f}"
    )

    print("\nPredicted class distribution:")

    for index, class_name in enumerate(class_names):
        print(f"{class_name:12s}: {counts[index]:4d}")

    return accuracy


# ============================================================
# 4. VALIDATION REPORT AND CONFUSION MATRIX
# ============================================================

def save_validation_report(results, class_names):
    """Print detailed metrics and save the validation matrix."""

    y_true = results["true"]
    y_pred = results["predicted"]

    print("\nVALIDATION CLASSIFICATION REPORT")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            digits=3,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
    )

    print("Confusion matrix (rows=true, columns=predicted):")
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
    ax.set_title("Baseline CNN — Validation Confusion Matrix")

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
    fig.savefig(PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nConfusion matrix saved: {PLOT_PATH.resolve()}")


# ============================================================
# 5. SAVE PER-IMAGE PREDICTIONS
# ============================================================

def save_predictions(all_results, class_names):
    """Save training and validation predictions for investigation."""

    with CSV_PATH.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "split",
            "image_path",
            "true_class",
            "predicted_class",
            "confidence",
            "correct",
        ])

        for split_name, results in all_results.items():
            for index, path in enumerate(results["paths"]):
                true_index = int(results["true"][index])
                pred_index = int(results["predicted"][index])

                writer.writerow([
                    split_name,
                    path,
                    class_names[true_index],
                    class_names[pred_index],
                    f"{results['confidence'][index]:.6f}",
                    true_index == pred_index,
                ])

    print(f"Prediction details saved: {CSV_PATH.resolve()}")


# ============================================================
# 6. MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH.resolve()}"
        )

    print("=" * 65)
    print("BASELINE CNN: TRAIN VS VALIDATION DIAGNOSTICS")
    print("=" * 65)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    loaded_data = {}

    for split_name in SPLITS:
        dataset, class_names, file_paths = load_split(split_name)

        if split_name == "train":
            reference_classes = class_names
        elif class_names != reference_classes:
            raise ValueError(
                f"Class mapping differs for split {split_name}."
            )

        loaded_data[split_name] = (
            dataset,
            class_names,
            file_paths,
        )

    if model.output_shape[-1] != len(reference_classes):
        raise ValueError(
            "Model output count does not match the class count."
        )

    print("\nClass mapping:")

    for index, name in enumerate(reference_classes):
        print(f"{index}: {name}")

    # Evaluate both splits in inference mode.
    all_results = {}

    for split_name in SPLITS:
        dataset, _, file_paths = loaded_data[split_name]

        print(f"\nEvaluating {split_name} split...")

        results = predict_split(
            model,
            dataset,
            file_paths,
        )

        all_results[split_name] = results

        print_split_summary(
            split_name,
            results,
            reference_classes,
        )

    # Directly compare the two inference accuracies.
    train_accuracy = accuracy_score(
        all_results["train"]["true"],
        all_results["train"]["predicted"],
    )

    valid_accuracy = accuracy_score(
        all_results["valid"]["true"],
        all_results["valid"]["predicted"],
    )

    print("\n" + "=" * 65)
    print("INFERENCE PERFORMANCE COMPARISON")
    print("=" * 65)
    print(f"Training accuracy:   {train_accuracy:.4f}")
    print(f"Validation accuracy: {valid_accuracy:.4f}")
    print(f"Accuracy difference: {train_accuracy - valid_accuracy:.4f}")

    if train_accuracy < 0.30:
        print(
            "\nDiagnostic direction: inference performance is also "
            "poor on training images. Investigate model state and "
            "training-versus-inference behaviour."
        )
    elif train_accuracy - valid_accuracy > 0.25:
        print(
            "\nDiagnostic direction: a large generalization gap "
            "is present. Investigate the data split and "
            "distribution differences."
        )
    else:
        print(
            "\nDiagnostic direction: inspect per-class metrics "
            "and the validation examples for more detail."
        )

    save_validation_report(
        all_results["valid"],
        reference_classes,
    )

    save_predictions(
        all_results,
        reference_classes,
    )

    print("\nNo retraining performed. Test set remains untouched.")
    print("=" * 65)


if __name__ == "__main__":
    main()
