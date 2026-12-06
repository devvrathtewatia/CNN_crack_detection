"""Synthetic regression check for BN train/inference behavior.

Set BN_GAP_TEST_MOMENTUM=0.99 to exercise the known high-momentum failure.
"""

import os

import numpy as np
import tensorflow as tf

from train import BN_MOMENTUM, build_model


SEED = 42
IMAGE_SIZE = (32, 32)
SAMPLES_PER_CLASS = 64
EPOCHS = 8
BATCH_SIZE = 32


def synthetic_neu_like_data():
    yy, xx = np.mgrid[:32, :32]
    patterns = np.stack([
        (xx // 4) % 2,
        (yy // 4) % 2,
        ((xx // 4) + (yy // 4)) % 2,
        ((xx + yy) // 4) % 2,
        ((xx % 8 < 2) & (yy % 8 < 2)),
        ((xx % 8 < 2) | (yy % 8 < 2)),
    ]).astype(np.float32)
    patterns = 40.0 + patterns * 175.0

    rng = np.random.default_rng(SEED)
    images = np.repeat(patterns[:, None, :, :], SAMPLES_PER_CLASS, axis=1)
    images += rng.normal(0, 10, size=images.shape).astype(np.float32)
    images = np.clip(images, 0, 255).reshape(-1, 32, 32, 1)
    labels = np.repeat(np.arange(6, dtype=np.int32), SAMPLES_PER_CLASS)
    order = rng.permutation(len(labels))
    return images[order], labels[order]


def accuracy(model, dataset, training):
    correct = total = 0
    for images, labels in dataset:
        predictions = tf.argmax(
            model(images, training=training), axis=1, output_type=labels.dtype
        )
        correct += int(tf.reduce_sum(tf.cast(predictions == labels, tf.int32)))
        total += int(tf.size(labels))
    return correct / total


def test_train_inference_accuracy_gap_is_small():
    tf.keras.utils.set_random_seed(SEED)
    images, labels = synthetic_neu_like_data()
    momentum = float(os.environ.get("BN_GAP_TEST_MOMENTUM", BN_MOMENTUM))

    train_ds = tf.data.Dataset.from_tensor_slices((images, labels))
    train_ds = train_ds.shuffle(
        len(labels), seed=SEED, reshuffle_each_iteration=True
    ).batch(BATCH_SIZE)
    eval_ds = tf.data.Dataset.from_tensor_slices((images, labels)).batch(BATCH_SIZE)
    train_mode_ds = tf.data.Dataset.from_tensor_slices((images, labels))
    train_mode_ds = train_mode_ds.shuffle(
        len(labels), seed=SEED, reshuffle_each_iteration=False
    ).batch(BATCH_SIZE)

    model = build_model(
        num_classes=6, image_size=IMAGE_SIZE, bn_momentum=momentum
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, epochs=EPOCHS, verbose=0, shuffle=False)

    inference_accuracy = accuracy(model, eval_ds, training=False)
    train_mode_model = tf.keras.models.clone_model(model)
    train_mode_model.set_weights(model.get_weights())
    tf.keras.utils.set_random_seed(SEED)
    train_mode_accuracy = accuracy(train_mode_model, train_mode_ds, training=True)
    gap = abs(inference_accuracy - train_mode_accuracy)
    print(
        f"momentum={momentum:.2f}: inference={inference_accuracy:.4f}, "
        f"training_mode={train_mode_accuracy:.4f}, gap={gap:.4f}"
    )

    assert gap < 0.15, (
        f"train/inference accuracy gap {gap:.3f} is at least 0.15 "
        f"for BN momentum {momentum:.2f}"
    )
