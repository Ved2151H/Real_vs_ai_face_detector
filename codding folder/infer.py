import torch
from torchvision import models, transforms
from PIL import Image
import sys
import os

from DataLoader import classes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("face_classifier.pth"))
model = model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# Inference function
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)

    return classes[predicted.item()]

# Example usage
if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else input("Enter image path: ")
    if not os.path.isfile(image_path):
        print("File not found!")
    else:
        result = predict_image(image_path)
        print(f"Predicted class: {result}")
