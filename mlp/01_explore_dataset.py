import medmnist
from medmnist import PneumoniaMNIST

# Load the dataset
train_dataset = PneumoniaMNIST(split="train", download=True)
val_dataset = PneumoniaMNIST(split="val", download=True)
test_dataset = PneumoniaMNIST(split="test", download=True)

# Display dataset information
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))

print("Image shape:", train_dataset[0][0].size)
print("First image label:", train_dataset[0][1])