from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train_random_forest, save_model
from src.evaluate_model import evaluate_model
from src.utils import print_banner

def main():
    print_banner()

    data = load_data("data/dataset.csv")
    X_train, X_test, y_train, y_test = preprocess_data(data, target_column="target")

    model = train_random_forest(X_train, y_train)
    accuracy = evaluate_model(model, X_test, y_test)
    save_model(model)

    print(f"\n✅ Project completed successfully with accuracy: {accuracy:.3f}")

if __name__ == "__main__":
    main()
