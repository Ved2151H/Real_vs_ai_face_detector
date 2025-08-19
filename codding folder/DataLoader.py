import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import torch

# Paths
train_dir = os.path.join('DataSet', 'train')
test_dir = os.path.join('DataSet', 'test')

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# Load datasets
train_data = datasets.ImageFolder(train_dir, transform=transform)
test_data = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

classes = train_data.classes

if __name__ == "__main__":
    print("Classes:", classes)
    images, labels = next(iter(train_loader))
    print("Image batch shape:", images.shape)
    print("Labels:", labels)
