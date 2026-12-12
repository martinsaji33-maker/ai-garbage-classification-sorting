from __future__ import annotations

from datetime import datetime, timezone
import json

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model_utils import (
    ARTIFACTS_DIR,
    IMG_SIZE,
    KERAS_MODEL_PATH,
    METADATA_PATH,
    WEIGHTS_PATH,
    load_weights_bundle,
)



def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model, class_names = load_weights_bundle()
    model.save(KERAS_MODEL_PATH)

    reloaded_model = keras.models.load_model(KERAS_MODEL_PATH, compile=False)
    dummy_input = np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)

    original_output = model.predict(dummy_input, verbose=0)
    reloaded_output = reloaded_model.predict(dummy_input, verbose=0)
    max_abs_diff = float(np.max(np.abs(original_output - reloaded_output)))

    metadata = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "class_count": len(class_names),
        "class_names": class_names,
        "input_shape": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "weights_file": WEIGHTS_PATH.name,
        "portable_model_file": KERAS_MODEL_PATH.name,
        "verification_max_abs_diff": max_abs_diff,
        "notes": "This portable .keras file was rebuilt from the verified weights-only artifact.",
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Portable model exported to: {KERAS_MODEL_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")
    print(f"Reload verification max absolute difference: {max_abs_diff:.10f}")


if __name__ == "__main__":
    main()
