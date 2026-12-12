# IPR Viva Notes

## Problem Statement

The goal of this project is to classify garbage images into waste categories and suggest an appropriate sorting action. This supports smarter waste segregation and can be extended for recycling assistance or smart-bin systems.

## Why EfficientNetB0

- EfficientNetB0 gives strong image-classification accuracy with relatively low computational cost.
- It is suitable for student systems because it balances performance and resource usage better than heavier CNNs.
- Transfer learning from ImageNet helps the model learn useful image features even with a moderate-sized custom dataset.

## Pipeline Summary

1. Input image is resized to 224 x 224 pixels to match the model's training input.
2. EfficientNetB0 extracts deep visual features.
3. A custom dense head predicts one of 12 garbage classes.
4. The GUI displays top predictions and a recommended sorting action.
5. In camera mode, temporal smoothing averages recent predictions for stability.

## Classes Used

- battery
- biological
- brown-glass
- cardboard
- clothes
- green-glass
- metal
- paper
- plastic
- shoes
- trash
- white-glass

## Main Strengths

- Supports both uploaded images and live webcam detection.
- Uses transfer learning for better performance than training a CNN from scratch.
- Includes class probabilities and real sorting guidance, not just a label.
- Has a cleaner and more reproducible project structure than the original draft version.

## Limitations

- Dataset imbalance is high, especially for `clothes`, so some classes may dominate predictions.
- Background clutter and low lighting can reduce confidence.
- Sorting guidance depends on local waste-management rules, so real-world deployment would need region-specific logic.
- Native Windows TensorFlow GPU support is limited in newer versions, so training is best done in WSL2 or Linux.

## Future Scope

- Add object detection to localize garbage items before classifying them.
- Add a larger and more balanced dataset.
- Add multilingual voice guidance for smart-bin use.
- Deploy the model on mobile or edge hardware.
- Connect the system to IoT-based smart waste bins.

## One-Line Summary For Presentation

This project uses EfficientNetB0-based transfer learning to classify garbage images into 12 categories and provide practical sorting suggestions through a desktop application with image-upload and live-camera support.
