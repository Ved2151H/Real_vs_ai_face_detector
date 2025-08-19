import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import tkinter as tk
from tkinter import filedialog, messagebox
from DataLoader import classes
from model import FaceClassifier
import os

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FaceClassifier(num_classes=len(classes))
model.load_state_dict(torch.load("face_classifier.pth", map_location=device))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Inference function
def predict_image(path):
    image = Image.open(path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)
    return classes[predicted.item()]

# GUI setup
def browse_image():
    path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if path and os.path.exists(path):
        label.config(text="Classifying...")
        result = predict_image(path)
        label.config(text=f"Prediction: {result}")
    else:
        messagebox.showerror("Error", "Invalid file selected.")

# Tkinter
app = tk.Tk()
app.title("Face Classifier")
app.geometry("300x150")

btn = tk.Button(app, text="Choose Image", command=browse_image)
btn.pack(pady=20)

label = tk.Label(app, text="Prediction: ", font=("Arial", 12))
label.pack()

app.mainloop()
