import os
import dill
import sys
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV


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


def evaluate_models(x_train, y_train, x_test, y_test, models, param_grids=None):
    """Tune the top two regression models and return the best test R2 result."""
    try:
        param_grids = param_grids or {}
        evaluated_models = []
        for key, model in models.items():
            model.fit(x_train, y_train)
            score = r2_score(y_test, model.predict(x_test))
            evaluated_models.append((score, key, model))

        top_models = sorted(evaluated_models, key=lambda result: result[0], reverse=True)[:2]
        tuned_models = []
        for _, key, model in top_models:
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grids.get(key, {}),
                scoring="r2",
                cv=5,
            )
            grid_search.fit(x_train, y_train)
            tuned_model = grid_search.best_estimator_
            score = r2_score(y_test, tuned_model.predict(x_test))
            tuned_models.append((score, key, tuned_model))

        best_score, best_model_name, best_model = max(tuned_models, key=lambda result: result[0])
        return (best_score,best_model_name,best_model)
    except Exception as exc:
        raise CustomException(exc, sys)
