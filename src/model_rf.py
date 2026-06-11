import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_DEPTH = None
MIN_SAMPLES_SPLIT = 2
N_JOBS = -1
AVERAGE = "weighted"
TOP_N_FEATURES = 10

X_TRAIN_PATH = Path("X_train.npy")
X_TEST_PATH = Path("X_test.npy")
Y_TRAIN_PATH = Path("y_train.npy")
Y_TEST_PATH = Path("y_test.npy")
MODEL_PATH = Path("model_rf.pkl")
RESULTS_PATH = Path("results_rf.json")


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


def print_top_feature_importances(model: RandomForestClassifier, top_n: int) -> None:
    """Print the top feature importances from a fitted Random Forest model."""
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:top_n]

    print(f"\nTop {top_n} Feature Importances:")
    for rank, feature_index in enumerate(top_indices, start=1):
        importance = importances[feature_index]
        print(f"{rank:2d}. feature_{feature_index}: {importance:.6f}")


def train_and_evaluate() -> dict:
    print("========== Random Forest Training ==========")
    print(f"random_state={RANDOM_STATE}")
    print(
        "n_estimators="
        f"{N_ESTIMATORS}, max_depth={MAX_DEPTH}, "
        f"min_samples_split={MIN_SAMPLES_SPLIT}, n_jobs={N_JOBS}"
    )

    print("\n1. Loading preprocessed npy files")
    X_train, X_test, y_train, y_test = load_arrays()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print("\n2. Training RandomForestClassifier")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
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

    print_top_feature_importances(model, TOP_N_FEATURES)

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, zero_division=0))

    print("\n4. Saving model and results")
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")

    results = {
        "model_name": "RandomForestClassifier",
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

    print("\n========== Random Forest Done ==========")
    return results


if __name__ == "__main__":
    train_and_evaluate()
