
from pathlib import Path
import argparse

import numpy as np
import tensorflow as tf
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "metal_defect_cnn_bn09.keras"
)

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path):
    """Load an image and prepare a grayscale model input."""

    image_path = Path(image_path).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path.resolve()}"
        )

    try:
        with Image.open(image_path) as image:
            image = image.convert("L")
            image_array = np.asarray(
                image,
                dtype=np.float32,
            )
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Could not read image {image_path}: {error}"
        ) from error

    # Add the single grayscale channel.
    image_tensor = tf.convert_to_tensor(
        image_array[..., np.newaxis],
        dtype=tf.float32,
    )

    # Match the training pipeline's 128 x 128 bilinear resize.
    image_tensor = tf.image.resize(
        image_tensor,
        IMAGE_SIZE,
        method="bilinear",
        antialias=False,
    )

    # Add the batch dimension: (1, 128, 128, 1).
    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0,
    )

    return image_tensor


# ============================================================
# PREDICTION
# ============================================================

def predict_defect(model, image_path, top_k=3):
    """Return the predicted class and top-k probabilities."""

    image_tensor = preprocess_image(image_path)

    probabilities = model(
        image_tensor,
        training=False,
    ).numpy()[0]

    if probabilities.shape != (len(CLASS_NAMES),):
        raise ValueError(
            f"Unexpected output shape: {probabilities.shape}"
        )

    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError(
            "Model returned non-finite prediction probabilities."
        )

    predicted_index = int(np.argmax(probabilities))

    top_indices = np.argsort(probabilities)[::-1][:top_k]

    return (
        CLASS_NAMES[predicted_index],
        float(probabilities[predicted_index]),
        [
            (CLASS_NAMES[index], float(probabilities[index]))
            for index in top_indices
        ],
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Classify a metal surface image into one of "
            "six defect categories."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the input image.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of highest-probability classes to display.",
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= len(CLASS_NAMES):
        parser.error(
            f"--top-k must be between 1 and {len(CLASS_NAMES)}."
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH.resolve()}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "Model output count does not match CLASS_NAMES."
        )

    label, confidence, top_predictions = predict_defect(
        model,
        args.image,
        top_k=args.top_k,
    )

    print("=" * 55)
    print("METAL SURFACE DEFECT PREDICTION")
    print("=" * 55)
    print(f"Image: {args.image.expanduser().resolve()}")
    print(f"Predicted class: {label}")
    print(f"Confidence: {confidence:.2%}")

    print(f"\nTop {args.top_k} predictions:")

    for rank, (class_name, probability) in enumerate(
        top_predictions,
        start=1,
    ):
        print(f"{rank}. {class_name:12s} {probability:.2%}")

    print("=" * 55)


if __name__ == "__main__":
    main()
