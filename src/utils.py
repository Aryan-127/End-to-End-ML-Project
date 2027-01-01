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


def evaluate_models(x_train, y_train, x_test, y_test, models):
    """Train and evaluate regression models, returning each model's test R2 score."""
    try:
        best_score = 0
        best_model_name = ""
        best_model = ""
        for key,model in models.items():
            model.fit(x_train,y_train)
            y_pred = model.predict(x_test)
            score = r2_score(y_test,y_pred)
            if(score>best_score):
                best_score = score 
                best_model_name = key
                best_model = model
        return (best_score,best_model_name,best_model)
    except Exception as exc:
        raise CustomException(exc, sys)
