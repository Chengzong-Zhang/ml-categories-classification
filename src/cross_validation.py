from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
N_SPLITS = 5
AVERAGE = "weighted"

DATA_PATH = Path("spambase.data")
RESULTS_PATH = Path("cv_results.csv")

METRIC_NAMES = ["accuracy", "precision", "recall", "f1"]


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the full Spambase dataset from a headerless CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    columns = [f"feature_{i}" for i in range(57)] + ["label"]
    df = pd.read_csv(path, header=None, names=columns)

    X = df.drop(columns="label")
    y = df["label"]
    return X, y


def build_models() -> dict[str, Pipeline]:
    """Create model pipelines with StandardScaler inside each pipeline."""
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
                ),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVC": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate weighted classification metrics for one validation fold."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, average=AVERAGE, zero_division=0
        ),
        "recall": recall_score(y_true, y_pred, average=AVERAGE, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=AVERAGE, zero_division=0),
    }


def print_fold_metrics(fold: int, metrics: dict[str, float]) -> None:
    """Print metrics for a single fold in a compact format."""
    print(
        f"Fold {fold}: "
        f"Accuracy={metrics['accuracy']:.6f}, "
        f"Precision={metrics['precision']:.6f}, "
        f"Recall={metrics['recall']:.6f}, "
        f"F1-score={metrics['f1']:.6f}"
    )


def cross_validate_model(
    model_name: str,
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, list[float]]:
    """Run stratified 5-fold cross-validation for one model pipeline."""
    print(f"\n========== {model_name} 5-Fold Cross Validation ==========")
    fold_scores = {metric: [] for metric in METRIC_NAMES}

    for fold, (train_index, valid_index) in enumerate(cv.split(X, y), start=1):
        X_train, X_valid = X.iloc[train_index], X.iloc[valid_index]
        y_train, y_valid = y.iloc[train_index], y.iloc[valid_index]

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_valid)

        metrics = calculate_metrics(y_valid, y_pred)
        for metric_name, value in metrics.items():
            fold_scores[metric_name].append(value)

        print_fold_metrics(fold, metrics)

    print(f"\n{model_name} Mean +/- Std:")
    for metric_name in METRIC_NAMES:
        values = np.array(fold_scores[metric_name])
        print(f"{metric_name.capitalize()}: {values.mean():.6f} +/- {values.std():.6f}")

    return fold_scores


def make_summary_row(model_name: str, fold_scores: dict[str, list[float]]) -> dict:
    """Convert one model's fold scores into a CSV-friendly summary row."""
    row = {"Model": model_name}

    for metric_name in METRIC_NAMES:
        values = np.array(fold_scores[metric_name])
        mean_value = values.mean()
        std_value = values.std()
        display_name = "F1-score" if metric_name == "f1" else metric_name.capitalize()

        row[f"{display_name} Mean"] = mean_value
        row[f"{display_name} Std"] = std_value
        row[f"{display_name} Mean +/- Std"] = f"{mean_value:.6f} +/- {std_value:.6f}"

    return row


def run_cross_validation() -> pd.DataFrame:
    print("========== Spambase 5-Fold Cross Validation ==========")
    print(f"Data file: {DATA_PATH}")
    print(
        "StandardScaler is placed inside each Pipeline to avoid data leakage "
        "between training and validation folds."
    )
    print(
        f"StratifiedKFold: n_splits={N_SPLITS}, shuffle=True, "
        f"random_state={RANDOM_STATE}"
    )

    print("\n1. Loading full dataset")
    X, y = load_data(DATA_PATH)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print("Label distribution:")
    print(y.value_counts().sort_index().to_string())

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    models = build_models()

    print("\n2. Running cross-validation")
    summary_rows = []
    for model_name, pipeline in models.items():
        fold_scores = cross_validate_model(model_name, pipeline, X, y, cv)
        summary_rows.append(make_summary_row(model_name, fold_scores))

    summary_df = pd.DataFrame(summary_rows)

    print("\n========== Final Summary ==========")
    display_columns = ["Model"] + [
        f"{display_name} Mean +/- Std"
        for display_name in ["Accuracy", "Precision", "Recall", "F1-score"]
    ]
    print(summary_df[display_columns].to_string(index=False))

    summary_df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved cross-validation results: {RESULTS_PATH}")
    print("\n========== Cross Validation Done ==========")

    return summary_df


if __name__ == "__main__":
    run_cross_validation()
