import tkinter as tk
from tkinter import filedialog, Label
from PIL import Image, ImageTk
import torch
from torchvision import models, transforms
import os

# Import classes from DataLoader
from DataLoader import classes

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model (match training architecture)
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("face_classifier.pth", map_location=device))
model = model.to(device)
model.eval()

# Transform (must match training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# Predict function
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)

    return classes[predicted.item()]

# Browse image
def browse_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")]
    )
    if file_path:
        display_image(file_path)
        prediction = predict_image(file_path)
        result_label.config(text=f"Predicted: {prediction}", fg="green", font=("Arial", 14, "bold"))

# Display selected image
def display_image(file_path):
    img = Image.open(file_path)
    img.thumbnail((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

# Tkinter GUI setup
root = tk.Tk()
root.title("Face Classifier GUI")
root.geometry("400x500")

# Widgets
title_label = Label(root, text="Face Classifier", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

browse_button = tk.Button(root, text="Browse Image", command=browse_image, font=("Arial", 12))
browse_button.pack(pady=5)

image_label = Label(root)
image_label.pack(pady=10)

result_label = Label(root, text="", font=("Arial", 12))
result_label.pack(pady=10)

# Run GUI
root.mainloop()
