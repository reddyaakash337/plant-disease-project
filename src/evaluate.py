import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------
# Dataset Path
# -----------------------------
DATASET_PATH = "/Users/aakashreddy/Desktop/Plant_Disease_Project/dataset/archive/PlantVillage"

# -----------------------------
# Settings
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# -----------------------------
# Load Validation Dataset
# -----------------------------
val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = val_dataset.class_names

# -----------------------------
# Load Model
# -----------------------------
model = tf.keras.models.load_model(
    "models/custom_cnn_model.keras"
)
print("\nModel output shape:")
print(model.output_shape)

print("\nDetected classes:")
print(class_names)
print("Total classes:", len(class_names))
# -----------------------------
# Predictions
# -----------------------------
y_true = np.concatenate([
    y for x, y in val_dataset
])

predictions = model.predict(val_dataset)

y_pred = np.argmax(predictions, axis=1)

# -----------------------------
# Classification Report
# -----------------------------
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print("\nClassification Report:\n")
print(report)

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(14, 14))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation=90
)

plt.title("Confusion Matrix")

plt.savefig(
    "figures/confusion_matrix.pdf",
    bbox_inches="tight"
)

plt.show()

print("Evaluation complete!")