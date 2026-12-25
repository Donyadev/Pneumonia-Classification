import torch
from cnn_model import CNN
from medmnist import PneumoniaMNIST
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

# Load the test dataset
transform = transforms.ToTensor()

test_dataset = PneumoniaMNIST(
    split="test",
    transform=transform,
    download=False
)

# Create a data loader
test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained model
model = CNN().to(device)

model_path = Path(__file__).resolve().parent / "best_cnn_model.pth"

model.load_state_dict(
    torch.load(model_path, map_location=device)
)
print("Best CNN model loaded successfully!")

model.eval()

# Store the actual labels and model predictions
all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

# Calculate evaluation metrics
print("Classification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    target_names=["Normal", "Pneumonia"]
))

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))