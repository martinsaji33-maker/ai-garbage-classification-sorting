# Demo Script

## 1. Opening Line

Good morning. My project is **AI-Based Garbage Classification and Sorting Using EfficientNetB0**.  
This prototype uses deep learning and computer vision to identify the type of garbage from an image and then suggest how it should be sorted.

## 2. Problem Statement

In daily life, waste is often mixed because people are not always sure which bin to use.  
This reduces recycling efficiency and creates environmental problems.  
My project tries to solve this by automatically classifying garbage into categories using AI.

## 3. Objective

The main objective of my project is:
- to classify garbage images into 12 categories
- to support both uploaded images and live camera input
- to provide a sorting suggestion along with the prediction

## 4. Technologies Used

I used:
- Python
- TensorFlow
- Keras
- OpenCV
- Tkinter
- EfficientNetB0 with transfer learning

## 5. Before Demo Clicks

Say this before showing the software:

This is the polished prototype version of my project.  
The model has already been trained, and now I will show the inference application.

## 6. Live App Demo Flow

### Step 1: Show the Home Screen

Say:

This is the main interface of my application.  
On the left side, we have the input preview section.  
On the right side, we have the prediction summary, confidence score, top-3 predictions, and suggested sorting action.

### Step 2: Upload Image Demo

Click: `Upload Image`

Say:

First, I will test the model using an uploaded image.  
Once I select the image, the system preprocesses it, passes it through the EfficientNetB0-based model, and predicts the garbage category.

After prediction appears, say:

Here, the model has predicted the class as **[say the predicted class]**.  
It also shows the confidence percentage and the top-3 possible classes.  
Below that, it gives a practical sorting suggestion, which makes the prototype more useful than simple classification alone.

### Step 3: Explain Top-3 Output

Say:

I included top-3 predictions because sometimes waste categories can look visually similar.  
So instead of only one answer, the system also shows other likely possibilities.

### Step 4: Live Camera Demo

Click: `Start Camera`

Say:

Now I will demonstrate real-time prediction using the webcam.  
The system captures frames from the camera, preprocesses them, predicts the class, and uses smoothing across recent frames so that the output is more stable.

When camera result appears, say:

This live output shows that the model can work not only on stored images but also in real-time.  
This makes it more suitable for future smart-bin or surveillance-based waste segregation systems.

### Step 5: Stop Camera

Say:

To stop the camera demo, I can press **Q** or **Escape**.

## 7. Model Explanation

Say:

For the model, I used EfficientNetB0 as the base architecture because it gives a good balance between accuracy and efficiency.  
Instead of training from scratch, I used transfer learning, which helps improve performance on a custom dataset with less training time.

## 8. Dataset Explanation

Say:

My dataset contains **15,515 images** divided into **12 classes**, such as battery, biological waste, cardboard, metal, paper, plastic, shoes, trash, and different glass categories.

If asked about limitations, say:

One important limitation is dataset imbalance.  
Some classes, especially clothes, have more images than others, which can affect prediction balance.

## 9. Key Strengths

Say:

The main strengths of this project are:
- it solves a real-world environmental problem
- it supports both image upload and live camera input
- it provides sorting guidance, not only class prediction
- it uses transfer learning for practical deep-learning performance

## 10. Limitations

Say:

The current prototype still has some limitations:
- performance may reduce in low light or cluttered backgrounds
- the dataset is imbalanced
- the system mainly focuses on one visible object at a time

## 11. Future Scope

Say:

In future, this project can be improved by:
- adding object detection for multiple waste items
- using a larger and more balanced dataset
- deploying it in mobile apps or smart bins
- integrating it with IoT-based waste management systems

## 12. Closing Line

Say:

So overall, this project demonstrates how AI and computer vision can be used for intelligent garbage classification and sorting.  
It is a practical prototype with strong future potential in smart waste management and recycling systems.

## 13. Very Short 1-Minute Version

My project is an AI-based garbage classification and sorting system built using EfficientNetB0 and transfer learning.  
It takes an uploaded image or live camera input, classifies the garbage into one of 12 categories, and gives a sorting suggestion.  
The main goal is to improve waste segregation using AI.  
The system shows confidence score, top-3 predictions, and live webcam support, which makes it suitable as a practical smart-waste prototype.  
Its main limitation is dataset imbalance, and in future it can be extended into IoT-enabled smart-bin systems.

## 14. Safe Backup Lines If Something Goes Wrong

If the prediction is slightly wrong:

This is a prototype model, so the output can vary depending on lighting, background, and dataset balance.  
But the system pipeline and inference flow are working correctly.

If the camera does not open:

The project also supports uploaded-image inference, which demonstrates the same trained model pipeline.  
The live-camera module depends on device camera access permissions.

If confidence is low:

Low confidence usually happens when the object is partially visible, far from the camera, or visually similar to another category.

## 15. Final Demo Order

Follow this exact order tomorrow:
1. Introduce project title and problem statement.
2. Explain objective in 2-3 lines.
3. Open the app and show the interface.
4. Test one uploaded image.
5. Explain prediction, confidence, and sorting suggestion.
6. Run live camera demo if possible.
7. Mention model, dataset, limitation, and future scope.
8. End with conclusion.
