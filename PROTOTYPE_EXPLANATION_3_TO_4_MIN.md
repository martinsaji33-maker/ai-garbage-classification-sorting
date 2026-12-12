# 3 To 4 Minute Prototype Explanation

Good morning everyone.

My project is **AI-Based Garbage Classification and Sorting Using EfficientNetB0**.

The main idea behind this prototype is to use artificial intelligence and computer vision to identify different types of garbage from an image and then suggest how that waste should be sorted. This project is based on a real-world problem, because in everyday life many people do not know which waste item should go into which bin. Because of that, recyclable and non-recyclable waste often get mixed together, which reduces recycling efficiency and creates environmental problems.

So, the goal of my prototype is to make waste segregation smarter, easier, and more automatic.

This system takes an image as input and classifies it into one of **12 garbage categories**. These categories include battery, biological waste, brown glass, cardboard, clothes, green glass, metal, paper, plastic, shoes, trash, and white glass. After classification, the system not only shows the predicted class, but also gives a **sorting suggestion**, which makes the prototype more practical.

For example, if the item is predicted as plastic, the system can suggest that it should be cleaned if needed and placed in a plastic recycling bin. If the item is classified as battery, it can indicate that it should go to an e-waste or hazardous-waste bin. So the project is not only doing classification, but also giving guidance for waste sorting.

In this prototype, I have provided **two input modes**.

The first mode is **uploaded image classification**. In this mode, the user selects an image from the computer, and the system processes it and predicts the class.

The second mode is **live camera classification**. In this mode, the webcam captures frames continuously, and the model predicts the class in real time. I also used smoothing across recent frames so that the live output becomes more stable and does not keep changing too quickly.

For the deep-learning model, I used **EfficientNetB0** with **transfer learning**. I selected this model because it gives a good balance between performance and efficiency. Instead of training a neural network from scratch, transfer learning allows us to use knowledge from a model that was already trained on a very large dataset. Then I added a custom classification head and adapted it for my garbage dataset. This approach saves training time and usually gives better performance on moderate-sized datasets.

The dataset used in this project contains **15,515 images** across **12 classes**. One important point is that the dataset is **imbalanced**. Some classes, especially clothes, contain many more images than some others. This is one of the limitations of the current prototype, because it can affect prediction quality and bias the model toward certain classes.

In terms of working, the system first resizes the input image to **224 by 224 pixels**, matching the model's training input. Then EfficientNetB0 extracts visual features from the image. The classification head predicts probabilities for all 12 classes, and the application shows the top prediction, confidence score, top-3 predictions, and a sorting suggestion.

This prototype has a few important strengths.

First, it solves a real environmental problem using AI.

Second, it supports both static image input and real-time camera input.

Third, it gives a sorting suggestion in addition to the predicted label.

Fourth, it uses transfer learning, which makes the system more practical and effective for a student-level project.

At the same time, this prototype also has some limitations.

The accuracy may reduce if the image has poor lighting, cluttered background, or if the object is partially visible.

Also, because the dataset is imbalanced, some classes may be recognized better than others.

Another limitation is that this version mainly focuses on one clear visible object at a time.

In future, this project can be improved in many ways. I can use a larger and more balanced dataset, add object detection for multiple waste items in one frame, deploy the project as a mobile or web application, and also connect it with IoT-based smart bins for automatic waste-management systems.

So, to conclude, this prototype shows how deep learning and computer vision can be applied to intelligent garbage classification and sorting. It is a practical AI-based system that can help improve waste segregation and has strong future scope for smart environmental applications.

Thank you.
