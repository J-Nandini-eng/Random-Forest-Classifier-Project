import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import os

def generate_synthetic_data(path="data/dataset.csv"):
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=42
    )
    df = pd.DataFrame(X, columns=[f"feature{i}" for i in range(1, 5)])
    df["target"] = y
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Synthetic dataset generated and saved to {path}")
    return df

def load_data(path):
    if not os.path.exists(path):
        print("⚠️ Dataset not found, generating synthetic dataset...")
        data = generate_synthetic_data(path)
    else:
        data = pd.read_csv(path)
        print(f"📁 Loaded dataset from {path}")
    return data

def preprocess_data(data, target_column):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("✅ Data preprocessed and split into train/test sets.")
    return X_train, X_test, y_train, y_test
