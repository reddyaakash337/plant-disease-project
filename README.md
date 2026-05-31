Explainable Plant Disease Detection System

Overview

This project presents an explainable deep learning system for plant disease detection using transfer learning techniques on leaf image datasets. The objective is to accurately classify plant diseases while improving interpretability in agricultural applications.

The system is developed using the PlantVillage dataset and employs MobileNetV2 as the primary transfer learning architecture for image classification.

Dataset

Dataset Used:
PlantVillage Dataset (Kaggle)

https://www.kaggle.com/datasets/emmarex/plantdisease

Total Classes: 15

Total Images: 20,638

Methodology

* Dataset preprocessing
* Image resizing (224 × 224)
* Train / Validation / Test split
* Data augmentation
* Transfer learning using MobileNetV2
* Model evaluation using:

  * Accuracy
  * Confusion Matrix
  * Precision
  * Recall
  * F1-score

Results

Model: MobileNetV2

Training Accuracy: 85.47%

Validation Accuracy: 87.76%

Test Accuracy: 87.66%

Weighted F1 Score: 0.87

Project Structure

```text
dataset/
notebooks/
models/
figures/
results/
report/
```

Author

Aakash Reddy
