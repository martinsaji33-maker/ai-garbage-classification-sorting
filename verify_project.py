from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model_utils import (
    DATASET_DIR,
    IMG_SIZE,
    KERAS_MODEL_PATH,
    WEIGHTS_PATH,
    load_class_names,
    load_inference_bundle,
    load_weights_bundle,
)



def dataset_counts(dataset_dir: Path) -> dict[str, int]:
    counts = {}
    if not dataset_dir.exists():
        return counts

    for class_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        counts[class_dir.name] = sum(1 for item in class_dir.iterdir() if item.is_file())
    return counts



def main() -> None:
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {keras.__version__}")

    class_names = load_class_names()
    print(f"Classes ({len(class_names)}): {class_names}")

    counts = dataset_counts(DATASET_DIR)
    if counts:
        total = sum(counts.values())
        print(f"Dataset path: {DATASET_DIR}")
        print(f"Total images: {total}")
        for label, count in counts.items():
            print(f"  - {label}: {count}")
    else:
        print(f"Dataset folder is missing or empty: {DATASET_DIR}")

    dummy_input = np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    portable_model, _ = load_inference_bundle()
    portable_output = portable_model.predict(dummy_input, verbose=0)
    print(f"Portable model check: OK, output shape = {portable_output.shape}")

    if WEIGHTS_PATH.exists():
        weights_model, _ = load_weights_bundle()
        weights_output = weights_model.predict(dummy_input, verbose=0)
        max_abs_diff = float(np.max(np.abs(weights_output - portable_output)))
        print(f"Training weights check: OK, output shape = {weights_output.shape}")
        print(f"Max prediction delta between weights and .keras model: {max_abs_diff:.10f}")
    else:
        print("Training-only weights are absent; the portable inference model is ready to use.")


if __name__ == "__main__":
    main()
