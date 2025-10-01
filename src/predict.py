import numpy as np
import joblib
import pandas as pd

def predict(model_path="models/svm_pipeline.pkl", 
            test_features="processed/test_features.npy", 
            test_labels="processed/test_labels.npy", 
            output_csv="predictions.csv"):

    model = joblib.load(model_path)
    print("Model loaded successfully!")

    X_test = np.load(test_features)
    y_test = np.load(test_labels)
    print(f"Test data loaded: {X_test.shape}, Labels: {y_test.shape}")

    y_pred = model.predict(X_test)

    df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    })
    df.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")

    print("\nPredictions:")
    print(df.head(15))

if __name__ == "__main__":
    predict()
