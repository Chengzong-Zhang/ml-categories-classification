import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
DATA_PATH = "spambase.data"
TEST_SIZE = 0.2

X_TRAIN_PATH = "X_train.npy"
X_TEST_PATH = "X_test.npy"
Y_TRAIN_PATH = "y_train.npy"
Y_TEST_PATH = "y_test.npy"
SCALER_PATH = "scaler.pkl"


def load_data(path: str = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load spambase.data and split it into features X and label y."""
    columns = [f"feature_{i}" for i in range(57)] + ["label"]
    df = pd.read_csv(path, header=None, names=columns)

    X = df.drop(columns="label")
    y = df["label"]
    return X, y


def print_class_distribution(name: str, y: np.ndarray) -> None:
    print(f"\n{name} 标签分布:")
    values, counts = np.unique(y, return_counts=True)
    total = len(y)

    for label in [0, 1]:
        count = counts[values.tolist().index(label)] if label in values else 0
        ratio = count / total if total else 0
        print(f"  label={label}: {count} ({ratio:.4f})")


def preprocess_and_save() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    print("========== Spambase 数据预处理开始 ==========")
    print(f"使用 random_state={RANDOM_STATE}")

    print(f"\n1. 加载数据: {DATA_PATH}")
    X, y = load_data(DATA_PATH)
    print(f"数据加载完成: X.shape={X.shape}, y.shape={y.shape}")

    print(f"\n2. 按 {int((1 - TEST_SIZE) * 100)}:{int(TEST_SIZE * 100)} 比例分层划分训练集和测试集")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n3. 使用 StandardScaler 标准化特征")
    print("仅使用训练集拟合 scaler，再分别转换训练集和测试集")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_array = y_train.to_numpy()
    y_test_array = y_test.to_numpy()

    print("\n4. 保存 numpy 数组和 scaler")
    np.save(X_TRAIN_PATH, X_train_scaled)
    np.save(X_TEST_PATH, X_test_scaled)
    np.save(Y_TRAIN_PATH, y_train_array)
    np.save(Y_TEST_PATH, y_test_array)
    joblib.dump(scaler, SCALER_PATH)

    print(f"已保存: {X_TRAIN_PATH}")
    print(f"已保存: {X_TEST_PATH}")
    print(f"已保存: {Y_TRAIN_PATH}")
    print(f"已保存: {Y_TEST_PATH}")
    print(f"已保存: {SCALER_PATH}")

    print("\n5. 划分结果统计")
    print(f"训练集样本数: {len(y_train_array)}")
    print(f"测试集样本数: {len(y_test_array)}")
    print_class_distribution("训练集", y_train_array)
    print_class_distribution("测试集", y_test_array)

    print("\n========== Spambase 数据预处理完成 ==========")
    return X_train_scaled, X_test_scaled, y_train_array, y_test_array, scaler


if __name__ == "__main__":
    preprocess_and_save()
