from __future__ import annotations

from pathlib import Path
import json
from typing import Sequence

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATASET_DIR = BASE_DIR / "dataset" / "garbage_classification"
_nested_dataset_dir = DATASET_DIR / "garbage_classification"
_expected_dataset_classes = (
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass",
)
if _nested_dataset_dir.is_dir() and all(
    (_nested_dataset_dir / class_name).is_dir()
    for class_name in _expected_dataset_classes
):
    DATASET_DIR = _nested_dataset_dir
CLASS_NAMES_PATH = ARTIFACTS_DIR / "class_names.json"
WEIGHTS_PATH = ARTIFACTS_DIR / "garbage_weights.weights.h5"
KERAS_MODEL_PATH = ARTIFACTS_DIR / "garbage_classifier_inference.keras"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
IMG_SIZE = (224, 224)

DISPLAY_NAMES = {
    "battery": "Battery",
    "biological": "Biological Waste",
    "brown-glass": "Brown Glass",
    "cardboard": "Cardboard",
    "clothes": "Clothes",
    "green-glass": "Green Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "shoes": "Shoes",
    "trash": "Trash",
    "white-glass": "White Glass",
}

SORTING_GUIDE = {
    "battery": "Dispose in an e-waste or hazardous waste bin. Do not mix with normal trash.",
    "biological": "Place in a wet-waste or compostable bin.",
    "brown-glass": "Place in a glass recycling bin if your local rules allow it.",
    "cardboard": "Flatten it and place it in a dry recyclable paper/cardboard bin.",
    "clothes": "Prefer reuse or donation. If unusable, send to textile recycling where available.",
    "green-glass": "Place in a glass recycling bin if your local rules allow it.",
    "metal": "Place in a dry recyclable metal bin.",
    "paper": "Keep it dry and place it in a paper recycling bin.",
    "plastic": "Clean it if needed and place it in a plastic recycling bin.",
    "shoes": "Prefer donation or reuse. If damaged, use textile or general waste rules.",
    "trash": "Place in the general waste bin.",
    "white-glass": "Place in a glass recycling bin if your local rules allow it.",
}


def ensure_project_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.replace("-", " ").title())



def load_class_names(path: Path = CLASS_NAMES_PATH) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Class names file not found: {path}")

    class_names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid class names content in {path}")

    return [str(name) for name in class_names]



def save_class_names(class_names: Sequence[str], path: Path = CLASS_NAMES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(class_names), indent=2), encoding="utf-8")



def build_classifier_model(num_classes: int, pretrained: bool = False):
    base_model = keras.applications.EfficientNetB0(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    base_model.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn_1")(x)
    x = layers.Dropout(0.40, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn_2")(x)
    x = layers.Dropout(0.30, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="garbage_classifier")
    return model, base_model



def load_inference_bundle(
    class_names_path: Path = CLASS_NAMES_PATH,
    model_path: Path = KERAS_MODEL_PATH,
):
    class_names = load_class_names(class_names_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Portable inference model not found: {model_path}")

    model = keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "The model output count does not match the number of class names. "
            "Use the matching model and class_names.json files."
        )
    return model, class_names


def load_weights_bundle(
    class_names_path: Path = CLASS_NAMES_PATH,
    weights_path: Path = WEIGHTS_PATH,
):
    class_names = load_class_names(class_names_path)
    model, _ = build_classifier_model(len(class_names), pretrained=False)

    if not weights_path.exists():
        raise FileNotFoundError(f"Training weights file not found: {weights_path}")

    model.load_weights(weights_path)
    return model, class_names



def preprocess_bgr_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None or frame.size == 0:
        raise ValueError("Received an empty frame for preprocessing.")

    # Match image_dataset_from_directory's default stretch resize used in training.
    resized = cv2.resize(frame, IMG_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    return np.expand_dims(rgb.astype(np.float32), axis=0)



def preprocess_pil_image(pil_image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return preprocess_bgr_frame(bgr)



def top_predictions(predictions: np.ndarray, class_names: Sequence[str], k: int = 3):
    scores = np.asarray(predictions, dtype=np.float32).reshape(-1)
    if scores.size != len(class_names):
        raise ValueError("Prediction size does not match the number of class names.")

    top_k = min(k, len(class_names))
    indices = np.argsort(scores)[-top_k:][::-1]
    return [(class_names[int(index)], float(scores[int(index)])) for index in indices]



def best_prediction(predictions: np.ndarray, class_names: Sequence[str]):
    return top_predictions(predictions, class_names, k=1)[0]



def sorting_tip(label: str) -> str:
    return SORTING_GUIDE.get(
        label,
        "Check your local waste-management guideline before disposal.",
    )

