import os
import shutil
import random

def split_data(source_dir, train_dir, test_dir, split_ratio=0.8):
    for class_name in ['ai', 'real']:
        class_source = os.path.join(source_dir, class_name)
        images = [f for f in os.listdir(class_source) if f.endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        split_idx = int(len(images) * split_ratio)

        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

        for img in train_imgs:
            shutil.copy(os.path.join(class_source, img), os.path.join(train_dir, class_name, img))
        for img in test_imgs:
            shutil.copy(os.path.join(class_source, img), os.path.join(test_dir, class_name, img))

source = r"D:\Subjects_Languages\Languages\ML_AI_generated_face_detector\ml_face_classifier\DataSet"
train = os.path.join(source, "train")
test = os.path.join(source, "test")

split_data(source, train, test)
