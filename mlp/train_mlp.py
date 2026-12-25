
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST
from mlp_model import MLP
from pathlib import Path
import random
import numpy as np

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Convert images to PyTorch tensors
transform = transforms.ToTensor()

# Load training and validation datasets
train_dataset = PneumoniaMNIST(
    split="train", transform=transform, download=False
)

val_dataset = PneumoniaMNIST(
    split="val", transform=transform, download=False
)

# Create data loaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

# Select the available device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize the model
model = MLP().to(device)

# Define the loss function
criterion = nn.CrossEntropyLoss()

# Define the optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Set the number of training epochs
epochs = 10
best_val_accuracy = 0.0

# Define the model save path
model_path = Path(__file__).resolve().parent / "best_mlp_model.pth"

# Train the model
for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )

    # Evaluate the model on validation data
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.squeeze().long().to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_accuracy = 100 * correct / total

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Save the best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        torch.save(model.state_dict(), model_path)

print("\nTraining completed!")
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
