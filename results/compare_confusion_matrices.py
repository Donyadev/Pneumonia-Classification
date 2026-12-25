
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

confusion_matrices = [
    np.array([[142, 92], [6, 384]]),
    np.array([[154, 80], [6, 384]]),
    np.array([[159, 75], [9, 381]])
]

model_names = ["MLP", "CNN", "ResNet18"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, matrix, name in zip(axes, confusion_matrices, model_names):
    ax.imshow(matrix, cmap="Blues")

    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Pneumonia"])
    ax.set_yticklabels(["Normal", "Pneumonia"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i, j], ha="center", va="center")

plt.tight_layout()

output_path = Path(__file__).resolve().parent / "confusion_matrices.png"
plt.savefig(output_path, dpi=300)
plt.show()
