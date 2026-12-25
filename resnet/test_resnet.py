
import torch
from pathlib import Path
from resnet_model import ResNet18
from medmnist import PneumoniaMNIST
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix

# Convert images to PyTorch tensors
transform = transforms.ToTensor()

# Load the test dataset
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
model = ResNet18().to(device)

model_path = Path(__file__).resolve().parent / "best_resnet_model.pth"

model.load_state_dict(
    torch.load(model_path, map_location=device)
)
print("Best ResNet18 model loaded successfully!")
model.eval()

# Store actual labels and predictions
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
