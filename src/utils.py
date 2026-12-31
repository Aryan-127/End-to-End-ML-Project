import os
import dill
import sys

from sklearn.metrics import r2_score


from src.exception import CustomException


def save_object(file_path, obj):
    """Save a Python object to disk using pickle."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            dill.dump(obj, file)
    except Exception as exc:
        raise CustomException(exc, sys)


def load_object(file_path):
    """Load a Python object from disk using pickle."""
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as exc:
        raise CustomException(exc, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models):
    """Train and evaluate regression models, returning each model's test R2 score."""
    try:
        report = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_test_pred = model.predict(X_test)
            report[name] = r2_score(y_test, y_test_pred)

        return report
    except Exception as exc:
        raise CustomException(exc, sys)
