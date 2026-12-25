
"""
Training script:
- Loads the Iris dataset from sklearn
- Splits data into training and testing sets
- Trains a Logistic Regression model
- Evaluates model performance
- Saves the model and metrics
"""

from pathlib import Path
import json
import joblib

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# Define project directories
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def main():

    # 1. Load Iris dataset
    print("Loading Iris dataset...")

    iris = load_iris()
    X, y = iris.data, iris.target

    # 2. Split dataset
    print("Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Train model
    print("Training Logistic Regression model...")

    model = LogisticRegression(
        max_iter=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    # 4. Evaluate model
    print("Evaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        target_names=iris.target_names,
        output_dict=True
    )

    # 5. Create artifacts directory
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Save trained model
    joblib.dump(model, MODEL_PATH)

    # 7. Save evaluation metrics
    metrics = {
        "accuracy": float(accuracy),
        "classification_report": report,
        "model": "LogisticRegression",
        "dataset": "Iris"
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    # 8. Display results
    print("\nTraining completed successfully!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
