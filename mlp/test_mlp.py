
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST
from mlp_model import MLP
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

# Convert images to PyTorch tensors
transform = transforms.ToTensor()

# Load the test dataset
test_dataset = PneumoniaMNIST(
    split="test", transform=transform, download=False
)

# Create the test data loader
test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)

# Select the available device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize the model
model = MLP().to(device)

# Define the model path
model_path = Path(__file__).resolve().parent / "best_mlp_model.pth"

# Load the best saved model
model.load_state_dict(
    torch.load(model_path, map_location=device)
)

print("Best MLP model loaded successfully!")

# Evaluate the model on test data
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Print evaluation results
print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Normal", "Pneumonia"],
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))
