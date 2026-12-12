# Project Synopsis

## Title
AI-Based Garbage Classification and Sorting Using EfficientNetB0

## Introduction
Waste segregation is an important step in modern waste management. In many real-world situations, garbage is mixed together because people are unsure how to sort it correctly. This project aims to solve that problem by using an image classification model to identify the type of garbage from an image and suggest an appropriate sorting action. The system supports both uploaded images and live camera input, making it useful for academic demonstration and future smart-bin applications.

## Problem Statement
Manual waste segregation is time-consuming, inconsistent, and often inaccurate. A smart system that can automatically classify garbage into categories can improve recycling efficiency and support cleaner waste management practices.

## Objective
The main objective of this project is to design and develop an AI-based garbage classification and sorting system that:
- Classifies garbage images into 12 categories.
- Suggests a suitable sorting or disposal action.
- Supports both static image upload and real-time webcam-based prediction.
- Demonstrates the use of transfer learning in a practical environmental application.

## Dataset
The dataset used in this project contains 15,515 images divided into 12 classes:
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

The dataset is imbalanced, with classes like `clothes` having significantly more samples than some other categories. This is an important limitation because it can affect model fairness and accuracy across classes.

## Methodology
This project uses EfficientNetB0 as the base convolutional neural network. Transfer learning is applied by using pretrained ImageNet weights for feature extraction and then training a custom classification head for the garbage classes. The workflow is as follows:
1. Input image is resized to 224 x 224 pixels to match the model's training input.
2. EfficientNetB0 extracts deep visual features.
3. A custom dense classification head predicts one of the 12 classes.
4. The application displays the predicted label, confidence score, top-3 predictions, and a sorting suggestion.
5. In live camera mode, temporal smoothing is applied across recent frames to make predictions more stable.

## Tools and Technologies Used
- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pillow
- Tkinter
- EfficientNetB0

## Output and Features
The developed application provides the following features:
- Image upload for garbage classification.
- Real-time camera-based detection.
- Top prediction with confidence score.
- Top-3 probability display.
- Sorting guidance for the detected waste item.
- Clean project structure with reusable training, export, and verification scripts.

## Result
The polished project successfully loads the verified trained weights, exports a portable inference model, and performs prediction correctly for all 12 classes. The system is suitable for academic presentation as a mini project in AI/ML because it demonstrates image classification, transfer learning, inference deployment, and a practical use case in waste management.

## Limitations
- Dataset imbalance can bias the model toward classes with more images.
- Performance may reduce for low-light, cluttered, or partially visible objects.
- The disposal suggestion is generic and may vary based on local waste-management rules.
- Native Windows GPU training support is limited in newer TensorFlow versions.

## Future Scope
This project can be extended by:
- Using a more balanced and larger dataset.
- Adding object detection for multiple waste items in one frame.
- Deploying the model on mobile devices or smart bins.
- Integrating IoT sensors for automated sorting systems.
- Adding multilingual voice guidance for end users.

## Conclusion
This project shows how deep learning can be used to support intelligent waste classification and sorting. By combining EfficientNetB0-based transfer learning with a user-friendly desktop application, the system provides a practical and meaningful solution for garbage segregation. It also offers strong potential for future extension into real-world smart waste management systems.
