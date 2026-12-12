# AI Garbage Classification and Sorting

A desktop prototype that classifies one garbage item from an image or webcam frame and suggests a sorting action. The classifier uses EfficientNetB0 with transfer learning and recognizes 12 classes.

## Features

- Classifies uploaded images and webcam frames.
- Displays the predicted class, confidence, and top three predictions.
- Provides a general sorting suggestion for the predicted class.
- Includes training, model export, and project verification scripts.

## Project Files

- `garbage_classifier_app.py` - desktop interface and inference.
- `model_utils.py` - shared model paths, preprocessing, and display helpers.
- `train_model.py` - trains the EfficientNetB0 classifier.
- `export_inference_model.py` - exports a portable `.keras` model from training weights.
- `verify_project.py` - checks the inference model and, when available, training weights and dataset counts.
- `artifacts/garbage_classifier_inference.keras` - portable model used by the app.
- `artifacts/class_names.json` - output label order for the model.
- `IPR_VIVA_NOTES.md`, `PROJECT_SYNOPSIS.md`, `VIVA_PRESENTATION_POINTS.md`, `DEMO_SCRIPT.md`, and `PROTOTYPE_EXPLANATION_3_TO_4_MIN.md` - presentation materials.

## Setup On Windows

Use Python 3.10 and PowerShell from this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the desktop application:

```powershell
.\.venv\Scripts\python.exe .\garbage_classifier_app.py
```

The app uses the portable model in `artifacts/`. The dataset and training-only weights are not required to run the app.

## Dataset And Retraining

The training dataset is not included in this GitHub project. The images come from the [Garbage Classification (12 classes) dataset on Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). Its data card describes the database as Open Database and the image contents as copyright of their original authors. Download the dataset directly from its source and follow its current terms; do not upload the image collection to this repository.

For training, extract the class folders so the directory looks like this:

```text
dataset/
  garbage_classification/
    battery/
    biological/
    brown-glass/
    cardboard/
    clothes/
    green-glass/
    metal/
    paper/
    plastic/
    shoes/
    trash/
    white-glass/
```

Then run:

```powershell
.\.venv\Scripts\python.exe .\train_model.py
```

Training saves the model and weights in `artifacts/`. The weights and dataset are ignored by Git. After training, create or refresh the portable model with:

```powershell
.\.venv\Scripts\python.exe .\export_inference_model.py
```

## Verification

```powershell
.\.venv\Scripts\python.exe .\verify_project.py
```

The portable model is checked even when the training dataset and weights are not present. Dataset counts and a comparison against training weights are shown when those local files are available.

## Dataset Counts In The Local Training Copy

The copy used during development had 15,515 images. Counts can differ from another download or dataset revision.

| Class | Images |
| --- | ---: |
| battery | 945 |
| biological | 985 |
| brown-glass | 607 |
| cardboard | 891 |
| clothes | 5,325 |
| green-glass | 629 |
| metal | 769 |
| paper | 1,050 |
| plastic | 865 |
| shoes | 1,977 |
| trash | 697 |
| white-glass | 775 |

The data is imbalanced, especially for clothes. No independent test-set accuracy is claimed in this repository; validation accuracy alone should not be presented as test accuracy.

## Model And Limitations

The app was checked with TensorFlow 2.21.0 and Keras 3.12.1. Predictions can be affected by lighting, clutter, object framing, and class imbalance. The sorting text is general guidance; local disposal rules can differ.

This repository does not select a software license. Add one only after deciding how you want others to reuse your code and checking your institution's requirements.
