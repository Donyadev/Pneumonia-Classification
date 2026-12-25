import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST

# Convert images to PyTorch tensors
transform = transforms.ToTensor()

# Load the datasets
train_dataset = PneumoniaMNIST(
    split="train", transform=transform, download=False
)

val_dataset = PneumoniaMNIST(
    split="val", transform=transform, download=False
)

test_dataset = PneumoniaMNIST(
    split="test", transform=transform, download=False
)

# Create data loaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)

# Inspect one batch
images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Image data type:", images.dtype)
print("Pixel value range:", images.min().item(), images.max().item())