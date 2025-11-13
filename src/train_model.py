from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    print("✅ Random Forest model trained successfully.")
    return model

def save_model(model, filename="models/random_forest_model.pkl"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    joblib.dump(model, filename)
    print(f"💾 Model saved to {filename}")
