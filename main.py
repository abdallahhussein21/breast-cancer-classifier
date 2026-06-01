from data_utils import preprocess_data
from models import get_models
from evaluation import evaluate_models

def main():
    X_train, X_test, y_train, y_test = preprocess_data()
    models = get_models()
    evaluate_models(models, X_train, y_train, X_test, y_test)

if __name__ == "__main__":
    main()