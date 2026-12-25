import torch
import torch.nn as nn
from torchvision import models


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = models.resnet18(weights=None)

        # Adapt the first layer for grayscale images
        self.model.conv1 = nn.Conv2d(
            1, 64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Replace the final layer for binary classification
        self.model.fc = nn.Linear(512, 2)

    def forward(self, x):
        return self.model(x)