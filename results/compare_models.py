
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

models = ["MLP", "CNN", "ResNet18"]

accuracy = [84.29, 86.22, 86.54]
f1_score = [0.83, 0.86, 0.86]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(x - width / 2, accuracy, width, label="Accuracy")
plt.bar(x + width / 2, np.array(f1_score) * 100, width, label="F1-score")

plt.xticks(x, models)
plt.ylabel("Percentage (%)")
plt.title("Model Performance Comparison")
plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_path = Path(__file__).resolve().parent / "model_comparison.png"
plt.savefig(output_path, dpi=300)
plt.show()
