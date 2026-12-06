
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import tensorflow as tf


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Metal Surface Defects Data"

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# New artifact names preserve the original baseline checkpoint.
MODEL_PATH = MODEL_DIR / "metal_defect_cnn_bn09.keras"
HISTORY_PATH = OUTPUT_DIR / "baseline_bn09_history.csv"
PLOT_PATH = OUTPUT_DIR / "baseline_bn09_training_curves.png"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

# 0.90 lets moving statistics adapt within each epoch; validation-loss
# early stopping at higher momentum was misled by stale BN statistics.
BN_MOMENTUM = 0.90

EXPECTED_CLASSES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted",
    "Rolled",
    "Scratches",
]

EXPECTED_BATCHES = {
    "Training": 52,
    "Validation": 3,
    "Testing": 3,
}

AUTOTUNE = tf.data.AUTOTUNE


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_split(split_name, shuffle=False):
    """Load one split and infer labels from class folders."""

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

    return dataset, dataset.class_names


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

def to_grayscale(images, labels):
    """Convert RGB-decoded BMP images to one grayscale channel."""

    images = tf.image.rgb_to_grayscale(images)
    return images, labels


def prepare_dataset(dataset):
    """Convert images to grayscale and prefetch batches."""

    dataset = dataset.map(
        to_grayscale,
        num_parallel_calls=AUTOTUNE,
    )

    return dataset.prefetch(AUTOTUNE)


# ============================================================
# 4. BASELINE CNN
# ============================================================

def build_model(num_classes, image_size=IMAGE_SIZE, bn_momentum=BN_MOMENTUM):
    """Build the baseline CNN with faster BN-statistic adaptation."""

    layers = tf.keras.layers

    inputs = tf.keras.Input(
        shape=(*image_size, 1),
        name="grayscale_image",
    )

    # Normalize input pixels from [0, 255] to [0, 1].
    x = layers.Rescaling(
        1.0 / 255.0,
        name="normalize_pixels",
    )(inputs)

    blocks = [
        (32, 0.10),
        (64, 0.15),
        (128, 0.20),
    ]

    for block_index, (filters, dropout_rate) in enumerate(
        blocks,
        start=1,
    ):
        x = layers.Conv2D(
            filters=filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"block{block_index}_conv1",
        )(x)

        x = layers.BatchNormalization(
            momentum=bn_momentum,
            name=f"block{block_index}_bn1",
        )(x)

        x = layers.Activation(
            "relu",
            name=f"block{block_index}_relu1",
        )(x)

        x = layers.Conv2D(
            filters=filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"block{block_index}_conv2",
        )(x)

        x = layers.BatchNormalization(
            momentum=bn_momentum,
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
            rate=dropout_rate,
            name=f"block{block_index}_dropout",
        )(x)

    # Aggregate spatial features without an enormous Flatten layer.
    x = layers.GlobalAveragePooling2D(
        name="global_average_pool",
    )(x)

    x = layers.Dense(
        128,
        use_bias=False,
        name="dense_features",
    )(x)

    x = layers.BatchNormalization(
        momentum=bn_momentum,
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
        inputs=inputs,
        outputs=outputs,
        name="metal_defect_cnn_bn09",
    )


# ============================================================
# 5. CALLBACKS
# ============================================================

def create_callbacks():
    """Save the best checkpoint and stop unproductive training."""

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )

    return [
        checkpoint,
        early_stopping,
        reduce_lr,
    ]


# ============================================================
# 6. SAVE METRICS AND PLOTS
# ============================================================

def save_training_history(history):
    """Export epoch metrics and create accuracy/loss plots."""

    metrics = history.history
    number_of_epochs = len(metrics["loss"])

    with HISTORY_PATH.open("w", newline="") as file:
        writer = csv.writer(file)

        metric_names = list(metrics.keys())
        writer.writerow(["epoch", *metric_names])

        for index in range(number_of_epochs):
            writer.writerow([
                index + 1,
                *(metrics[name][index] for name in metric_names),
            ])

    epochs = range(1, number_of_epochs + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(
        epochs,
        metrics["accuracy"],
        label="Training accuracy",
    )
    axes[0].plot(
        epochs,
        metrics["val_accuracy"],
        label="Validation accuracy",
    )
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        epochs,
        metrics["loss"],
        label="Training loss",
    )
    axes[1].plot(
        epochs,
        metrics["val_loss"],
        label="Validation loss",
    )
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Baseline CNN — BatchNormalization Momentum 0.90")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nTraining history saved: {HISTORY_PATH.resolve()}")
    print(f"Training curves saved: {PLOT_PATH.resolve()}")


# ============================================================
# 7. MAIN TRAINING PIPELINE
# ============================================================

def main():
    """Validate, train, and save the controlled BN experiment."""

    tf.keras.utils.set_random_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR.resolve()}"
        )

    print("=" * 65)
    print("METAL SURFACE DEFECT CLASSIFICATION")
    print("BASELINE EXPERIMENT — BN MOMENTUM 0.90")
    print("=" * 65)

    # Load splits. Do not use the test set for model selection.
    train_ds, train_classes = load_split(
        "train",
        shuffle=True,
    )

    valid_ds, valid_classes = load_split(
        "valid",
        shuffle=False,
    )

    test_ds, test_classes = load_split(
        "test",
        shuffle=False,
    )

    expected_classes = sorted(EXPECTED_CLASSES)

    if train_classes != expected_classes:
        raise ValueError(
            f"Unexpected training classes: {train_classes}"
        )

    if valid_classes != train_classes:
        raise ValueError("Validation class mapping differs.")

    if test_classes != train_classes:
        raise ValueError("Test class mapping differs.")

    print("\nClass mapping:")

    for index, class_name in enumerate(train_classes):
        print(f"{index}: {class_name}")

    train_ds = prepare_dataset(train_ds)
    valid_ds = prepare_dataset(valid_ds)
    test_ds = prepare_dataset(test_ds)

    print("\nDataset batch counts:")

    for name, dataset in [
        ("Training", train_ds),
        ("Validation", valid_ds),
        ("Testing", test_ds),
    ]:
        batch_count = int(
            tf.data.experimental.cardinality(dataset).numpy()
        )

        print(f"{name:12s}: {batch_count}")

        if batch_count != EXPECTED_BATCHES[name]:
            raise ValueError(
                f"{name}: expected {EXPECTED_BATCHES[name]} batches, "
                f"got {batch_count}."
            )

    # Verify the input tensor before training.
    images, labels = next(iter(train_ds))

    print("\nInput validation:")
    print(f"Image shape: {images.shape}")
    print(f"Label shape: {labels.shape}")
    print(
        f"Pixel range: {float(tf.reduce_min(images).numpy()):.1f} "
        f"to {float(tf.reduce_max(images).numpy()):.1f}"
    )

    if tuple(images.shape[1:]) != (128, 128, 1):
        raise ValueError(f"Unexpected image shape: {images.shape}")

    # Build a fresh model rather than loading either prior checkpoint.
    model = build_model(
        num_classes=len(train_classes),
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3,
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\nModel architecture:")
    model.summary()

    print("\nControlled experiment:")
    print(f"BatchNormalization momentum: {BN_MOMENTUM}")
    print("Other architecture settings: unchanged")
    print("Data augmentation: disabled")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Best-model checkpoint: {MODEL_PATH.resolve()}")

    # The tf.data training pipeline already shuffles the images,
    # so disable Keras' redundant fit-level shuffle argument.
    print("\nStarting training...\n")

    history = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=EPOCHS,
        callbacks=create_callbacks(),
        shuffle=False,
        verbose=1,
    )

    save_training_history(history)

    # Report the lowest validation-loss epoch.
    val_losses = history.history["val_loss"]
    best_index = int(tf.math.argmin(val_losses).numpy())

    best_epoch = best_index + 1
    best_val_loss = val_losses[best_index]
    best_val_accuracy = history.history["val_accuracy"][best_index]

    print("\n" + "=" * 65)
    print("BN MOMENTUM 0.90 EXPERIMENT COMPLETE")
    print("=" * 65)
    print(f"Epochs completed: {len(val_losses)}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy at best epoch: {best_val_accuracy:.4f}")
    print(f"Model saved: {MODEL_PATH.resolve()}")
    print(f"History saved: {HISTORY_PATH.resolve()}")
    print(f"Curves saved: {PLOT_PATH.resolve()}")
    print("\nTest-set images have not been evaluated.")
    print("=" * 65)


if __name__ == "__main__":
    main()
