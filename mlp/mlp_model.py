
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST


# Define the MLP model
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        # Define the layers of the neural network
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    # Define how data passes through the model
    def forward(self, x):
        return self.layers(x)


# Test the model
if __name__ == "__main__":

    transform = transforms.ToTensor()

    train_dataset = PneumoniaMNIST(
        split="train",
        transform=transform,
        download=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    model = MLP()

    images, labels = next(iter(train_loader))

    outputs = model(images)

    print("Input shape:", images.shape)
    print("Output shape:", outputs.shape)
