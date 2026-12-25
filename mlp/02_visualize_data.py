from collections import Counter
import matplotlib.pyplot as plt
from medmnist import PneumoniaMNIST

# Load the training dataset
train_dataset = PneumoniaMNIST(split="train", download=False)

# Count the number of images in each class
labels = train_dataset.labels.flatten().astype(int)
class_counts = Counter(labels)

for label, count in sorted(class_counts.items()):
    percentage = count / len(labels) * 100
    class_name = "Normal" if label == 0 else "Pneumonia"
    print(f"{class_name}: {count} images ({percentage:.2f}%)")

# Find one image from each class
sample_indices = {}

for index, label in enumerate(labels):
    if label not in sample_indices:
        sample_indices[label] = index

    if len(sample_indices) == 2:
        break

# Display sample images
fig, axes = plt.subplots(1, 2, figsize=(8, 4))

for ax, label in zip(axes, [0, 1]):
    image, _ = train_dataset[sample_indices[label]]
    class_name = "Normal" if label == 0 else "Pneumonia"

    ax.imshow(image, cmap="gray", interpolation="bilinear")
    ax.set_title(class_name)
    ax.axis("off")

plt.tight_layout()
plt.show()