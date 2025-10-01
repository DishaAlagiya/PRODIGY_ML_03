# src/train_model.py
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

def train(features_train="processed/train_features.npy", labels_train="processed/train_labels.npy",
          features_test="processed/test_features.npy", labels_test="processed/test_labels.npy",
          model_out="models/svm_pipeline.pkl", n_components=100):
    
    os.makedirs(os.path.dirname(model_out), exist_ok=True)

    X_train = np.load(features_train)
    y_train = np.load(labels_train)
    X_test = np.load(features_test)
    y_test = np.load(labels_test)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=min(n_components, X_train.shape[1]))),
        ('svc', SVC(kernel='rbf', probability=True, class_weight='balanced'))
    ])

    print("Training SVM pipeline...")
    pipe.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['cat', 'dog']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(pipe, model_out)
    print(f"Model saved to {model_out}")

    with open("outputs/metrics.txt", "w") as f:
        f.write(f"accuracy:{acc}\n")
    print("Metrics saved to outputs/metrics.txt")

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    train()
