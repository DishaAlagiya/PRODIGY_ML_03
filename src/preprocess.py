import os
import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

def extract_hog(image, resize=(128,128)):
    img = cv2.imread(image)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, resize)
    features = hog(resized,
                   orientations=9,
                   pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2),
                   block_norm='L2-Hys',
                   visualize=False,
                   feature_vector=True)
    return features

def load_images_from_folder(folder, label, resize=(128,128)):
    X, y = [], []
    for fname in tqdm(os.listdir(folder), desc=f"Processing {folder}"):
        path = os.path.join(folder, fname)
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        feats = extract_hog(path, resize)
        if feats is not None:
            X.append(feats)
            y.append(label)
    return X, y

def preprocess(base_dir="data", output_dir="processed"):
    os.makedirs(output_dir, exist_ok=True)

    # Training data
    train_cats = os.path.join(base_dir, "training_set", "cats")
    train_dogs = os.path.join(base_dir, "training_set", "dogs")

    X_train_cats, y_train_cats = load_images_from_folder(train_cats, 0)
    X_train_dogs, y_train_dogs = load_images_from_folder(train_dogs, 1)

    X_train = np.array(X_train_cats + X_train_dogs)
    y_train = np.array(y_train_cats + y_train_dogs)

    np.save(os.path.join(output_dir, "train_features.npy"), X_train)
    np.save(os.path.join(output_dir, "train_labels.npy"), y_train)
    print(f"Saved training features and labels. Shape: {X_train.shape}, {y_train.shape}")

    # Test data
    test_cats = os.path.join(base_dir, "test_set", "cats")
    test_dogs = os.path.join(base_dir, "test_set", "dogs")

    X_test_cats, y_test_cats = load_images_from_folder(test_cats, 0)
    X_test_dogs, y_test_dogs = load_images_from_folder(test_dogs, 1)

    X_test = np.array(X_test_cats + X_test_dogs)
    y_test = np.array(y_test_cats + y_test_dogs)

    np.save(os.path.join(output_dir, "test_features.npy"), X_test)
    np.save(os.path.join(output_dir, "test_labels.npy"), y_test)
    print(f"Saved test features and labels. Shape: {X_test.shape}, {y_test.shape}")

if __name__ == "__main__":
    preprocess()
