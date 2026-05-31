import tensorflow as tf
import matplotlib.pyplot as plt

# Dataset path
DATASET_PATH = "/Users/aakashreddy/Desktop/Plant_Disease_Project/dataset/archive/PlantVillage"

# Settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Get class names
class_names = dataset.class_names

print("\nClasses:")
print(class_names)

# Create figure
plt.figure(figsize=(12, 12))

for images, labels in dataset.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)

        plt.imshow(images[i].numpy().astype("uint8"))

        # Correct disease label
        label = class_names[int(labels[i])]
        plt.title(label, fontsize=8)

        plt.axis("off")

plt.tight_layout()

# Save high quality figure
plt.savefig(
    "figures/sample_dataset_images.pdf",
    bbox_inches="tight"
)

plt.show()

print("Figure saved successfully!")