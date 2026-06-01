import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def evaluate_models(models, X_train, y_train, X_test, y_test, cv_folds=5, random_state=42):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    results = []

    for name, model in models.items():
        # Cross validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        # Fit on full training set then test
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        test_acc = float(accuracy_score(y_test, preds))

        results.append({
            "Model": name,
            f"CV Mean Accuracy ({cv_folds}-fold)": cv_mean,
            "CV Std": cv_std,
            "Test Accuracy": test_acc
        })

        # Detailed output
        print("\n==============================")
        print(f"Model: {name}")
        print(f"Test Accuracy: {test_acc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, preds))
        print("Classification Report:")
        print(classification_report(y_test, preds))

    # Comparison table
    df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n==============================")
    print("Model Comparison Table")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return df