import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC


RANDOM_STATE = 42
C = 1.0
KERNEL = "rbf"
GAMMA = "scale"
PROBABILITY = True
AVERAGE = "weighted"

X_TRAIN_PATH = Path("X_train.npy")
X_TEST_PATH = Path("X_test.npy")
Y_TRAIN_PATH = Path("y_train.npy")
Y_TEST_PATH = Path("y_test.npy")
MODEL_PATH = Path("model_svm.pkl")
RESULTS_PATH = Path("results_svm.json")


def load_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed train/test arrays produced by Task 2."""
    required_paths = [X_TRAIN_PATH, X_TEST_PATH, Y_TRAIN_PATH, Y_TEST_PATH]
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required npy file(s): " + ", ".join(missing_paths)
        )

    X_train = np.load(X_TRAIN_PATH)
    X_test = np.load(X_TEST_PATH)
    y_train = np.load(Y_TRAIN_PATH)
    y_test = np.load(Y_TEST_PATH)
    return X_train, X_test, y_train, y_test


def train_and_evaluate() -> dict:
    print("========== SVM Training ==========")
    print("Input data should already be standardized by StandardScaler.")
    print(f"random_state={RANDOM_STATE}")
    print(
        f"C={C}, kernel='{KERNEL}', gamma='{GAMMA}', "
        f"probability={PROBABILITY}"
    )

    print("\n1. Loading preprocessed npy files")
    X_train, X_test, y_train, y_test = load_arrays()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print("\n2. Training SVC")
    print("SVM with RBF kernel may take some time when probability=True.")
    model = SVC(
        C=C,
        kernel=KERNEL,
        gamma=GAMMA,
        probability=PROBABILITY,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    print("\n3. Evaluating model")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred, average=AVERAGE, zero_division=0)
    recall = recall_score(y_test, y_test_pred, average=AVERAGE, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, average=AVERAGE, zero_division=0)

    print(f"Train Accuracy: {train_acc:.6f}")
    print(f"Test Accuracy: {test_acc:.6f}")
    print(f"Precision ({AVERAGE}): {precision:.6f}")
    print(f"Recall ({AVERAGE}): {recall:.6f}")
    print(f"F1-score ({AVERAGE}): {f1:.6f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, zero_division=0))

    print("\n4. Saving model and results")
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")

    results = {
        "model_name": "SVC",
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "y_prob": y_prob.tolist(),
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved results: {RESULTS_PATH}")

    print("\n========== SVM Done ==========")
    return results


if __name__ == "__main__":
    train_and_evaluate()
