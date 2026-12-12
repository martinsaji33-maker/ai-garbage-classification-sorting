from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model_utils import (
    ARTIFACTS_DIR,
    DATASET_DIR,
    IMG_SIZE,
    KERAS_MODEL_PATH,
    WEIGHTS_PATH,
    build_classifier_model,
    ensure_project_dirs,
    save_class_names,
)

AUTOTUNE = tf.data.AUTOTUNE


def enable_gpu_memory_growth() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("No GPU detected. Training will run on CPU.")
        return

    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU memory growth enabled for {len(gpus)} device(s).")
    except RuntimeError as exc:
        print(f"GPU setup warning: {exc}")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the garbage classification model.")
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR, help="Dataset root directory.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for training.")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--stage1-epochs", type=int, default=12, help="Epochs for classifier head training.")
    parser.add_argument("--fine-tune-epochs", type=int, default=18, help="Epochs for fine-tuning.")
    parser.add_argument("--unfreeze-layers", type=int, default=60, help="Number of EfficientNet layers to unfreeze.")
    parser.add_argument("--shuffle-buffer", type=int, default=512, help="Shuffle buffer size.")
    return parser



def build_augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.10),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.10, 0.10),
            layers.RandomBrightness(0.10),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )



def make_datasets(args):
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    train_raw = keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=args.validation_split,
        subset="training",
        seed=args.seed,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        label_mode="int",
    )

    val_ds = keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=args.validation_split,
        subset="validation",
        seed=args.seed,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        label_mode="int",
    )

    class_names = list(train_raw.class_names)
    augmentation = build_augmentation()

    def augment(images, labels):
        return augmentation(images, training=True), labels

    train_ds = (
        train_raw.shuffle(args.shuffle_buffer, seed=args.seed)
        .map(augment, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names



def build_callbacks() -> list[keras.callbacks.Callback]:
    checkpoint_path = ARTIFACTS_DIR / "best_checkpoint.weights.h5"
    return [
        keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    ensure_project_dirs()
    enable_gpu_memory_growth()
    tf.keras.utils.set_random_seed(args.seed)

    train_ds, val_ds, class_names = make_datasets(args)
    save_class_names(class_names)

    print(f"Detected {len(class_names)} classes: {class_names}")

    model, base_model = build_classifier_model(len(class_names), pretrained=True)
    callbacks = build_callbacks()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n=== Stage 1: Train classifier head ===")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage1_epochs,
        callbacks=callbacks,
    )

    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - args.unfreeze_layers)

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    for layer in base_model.layers[freeze_until:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n=== Stage 2: Fine-tune EfficientNetB0 ===")
    initial_epoch = len(history1.epoch)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epoch + args.fine_tune_epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
    )

    model.save_weights(WEIGHTS_PATH)
    model.save(KERAS_MODEL_PATH)

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=1)
    print(f"\nValidation accuracy: {val_accuracy:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Weights saved to: {WEIGHTS_PATH}")
    print(f"Portable Keras model saved to: {KERAS_MODEL_PATH}")


if __name__ == "__main__":
    main()
