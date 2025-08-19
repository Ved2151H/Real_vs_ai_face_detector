import os

def count_images(folder):
    count = 0
    for root, dirs, files in os.walk(folder):
        count += len([f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    return count

train_dir = 'dataset/train'
test_dir = 'dataset/test'

print("Training images:", count_images(train_dir))
print("Testing images:", count_images(test_dir))
