
from pathlib import Path

import numpy as np
import tensorflow as tf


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

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
PROBE_BATCHES = 4

EXPECTED_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]


# ============================================================
# 2. LOAD A DATASET SPLIT
# ============================================================

def load_split(split_name):
    """Load a split and preserve its class mapping."""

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

    # IMPORTANT: capture class names before transforming the dataset.
    class_names = dataset.class_names

    if class_names != sorted(EXPECTED_CLASSES):
        raise ValueError(
            f"Unexpected class mapping for {split_name}: "
            f"{class_names}"
        )

    def to_grayscale(images, labels):
        return tf.image.rgb_to_grayscale(images), labels

    dataset = dataset.map(
        to_grayscale,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, class_names


# ============================================================
# 3. INSPECT BATCH NORMALIZATION STATISTICS
# ============================================================

def inspect_batch_norm(model):
    """Report saved BatchNormalization moving statistics."""

    print("\n" + "=" * 65)
    print("BATCH NORMALIZATION STATISTICS")
    print("=" * 65)

    bn_layers = [
        layer
        for layer in model.layers
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization,
        )
    ]

    if not bn_layers:
        print("No BatchNormalization layers found.")
        return

    for layer in bn_layers:
        moving_mean = layer.moving_mean.numpy()
        moving_var = layer.moving_variance.numpy()

        print(f"\nLayer: {layer.name}")
        print(
            f"Moving mean: min={moving_mean.min():.5f}, "
            f"max={moving_mean.max():.5f}, "
            f"mean_abs={np.mean(np.abs(moving_mean)):.5f}"
        )
        print(
            f"Moving variance: min={moving_var.min():.5f}, "
            f"max={moving_var.max():.5f}, "
            f"mean={moving_var.mean():.5f}"
        )

        if not (
            np.all(np.isfinite(moving_mean))
            and np.all(np.isfinite(moving_var))
        ):
            print("WARNING: Non-finite moving statistics detected.")

        if np.any(moving_var < 0):
            print("WARNING: Negative moving variance detected.")


# ============================================================
# 4. COMPARE INFERENCE AND TRAINING MODES
# ============================================================

def probe_split(
    inference_model,
    training_probe_model,
    split_name,
):
    """
    Compare predictions on the same images.

    Inference mode:
        Uses saved BatchNormalization moving statistics
        and disables Dropout.

    Training-mode probe:
        Uses current-batch BatchNormalization statistics
        and activates Dropout.

    The training-mode result is diagnostic, not a final metric.
    """

    dataset, class_names = load_split(split_name)

    y_true = []
    y_inference = []
    y_training_mode = []

    for batch_index, (images, labels) in enumerate(dataset):
        if batch_index >= PROBE_BATCHES:
            break

        y_true.extend(labels.numpy().tolist())

        # Normal inference using the saved model.
        inference_probs = inference_model(
            images,
            training=False,
        ).numpy()

        # Diagnostic inference using a separate model copy.
        training_probs = training_probe_model(
            images,
            training=True,
        ).numpy()

        y_inference.extend(
            np.argmax(inference_probs, axis=1).tolist()
        )

        y_training_mode.extend(
            np.argmax(training_probs, axis=1).tolist()
        )

    y_true = np.asarray(y_true)
    y_inference = np.asarray(y_inference)
    y_training_mode = np.asarray(y_training_mode)

    if len(y_true) == 0:
        raise RuntimeError(
            f"No images loaded for split: {split_name}"
        )

    inference_accuracy = np.mean(
        y_inference == y_true
    )

    training_mode_accuracy = np.mean(
        y_training_mode == y_true
    )

    print(f"\n--- {split_name.upper()} ---")
    print(f"Images probed: {len(y_true)}")
    print(f"Inference-mode accuracy: {inference_accuracy:.4f}")
    print(
        "Training-mode probe accuracy: "
        f"{training_mode_accuracy:.4f}"
    )

    print("\nPredicted classes in inference mode:")

    counts = np.bincount(
        y_inference,
        minlength=len(class_names),
    )

    for index, class_name in enumerate(class_names):
        print(f"{class_name:12s}: {counts[index]:4d}")

    print("\nPredicted classes in training mode:")

    counts = np.bincount(
        y_training_mode,
        minlength=len(class_names),
    )

    for index, class_name in enumerate(class_names):
        print(f"{class_name:12s}: {counts[index]:4d}")

    return inference_accuracy, training_mode_accuracy


# ============================================================
# 5. MAIN
# ============================================================

def main():
    tf.keras.utils.set_random_seed(42)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.resolve()}"
        )

    print("=" * 65)
    print("MODEL MODE DIAGNOSTIC")
    print("=" * 65)

    # Load the saved baseline checkpoint.
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    print(f"Loaded model: {MODEL_PATH.resolve()}")
    print(f"Model parameters: {model.count_params():,}")

    inspect_batch_norm(model)

    # Make an independent copy for training-mode probes.
    # Calls with training=True can update BN moving statistics,
    # so the original inference model must remain untouched.
    training_probe_model = tf.keras.models.clone_model(model)
    training_probe_model.set_weights(model.get_weights())

    results = {}

    for split_name in ("train", "valid"):
        results[split_name] = probe_split(
            inference_model=model,
            training_probe_model=training_probe_model,
            split_name=split_name,
        )

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    for split_name, (
        inference_accuracy,
        training_mode_accuracy,
    ) in results.items():
        print(f"\n{split_name.upper()}:")
        print(f"Inference mode:       {inference_accuracy:.4f}")
        print(f"Training-mode probe:  {training_mode_accuracy:.4f}")

    print("\nInterpretation:")
    print(
        "- A large improvement in training mode suggests that "
        "BatchNormalization statistics and/or Dropout behaviour "
        "deserve further investigation."
    )
    print(
        "- Poor performance in both modes calls for broader "
        "investigation of the training process and data."
    )
    print(
        "- Training-mode accuracy is not a fair final evaluation "
        "because Dropout is active and batch statistics are used."
    )

    print("\nOriginal saved model was not modified or overwritten.")
    print("No retraining performed. Test set remains untouched.")
    print("=" * 65)


if __name__ == "__main__":
    main()
