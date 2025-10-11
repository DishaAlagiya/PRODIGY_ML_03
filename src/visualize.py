import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def visualize(model_path="models/svm_pipeline.pkl",
              test_features="processed/test_features.npy",
              test_labels="processed/test_labels.npy"):
    
    # Load model and data
    print("Loading model and test data...")
    model = joblib.load(model_path)
    X_test = np.load(test_features)
    y_test = np.load(test_labels)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog'])
    plt.title("Cat vs Dog Classification - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    # Show sample predictions
    df = pd.DataFrame({
        "Actual": ["Cat" if a == 0 else "Dog" for a in y_test],
        "Predicted": ["Cat" if p == 0 else "Dog" for p in y_pred]
    })
    print("\nSample Predictions:")
    print(df.head(15))

if __name__ == "__main__":
    visualize()
