import os,sys 
import pandas as pd 
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor 
from sklearn.tree import DecisionTreeRegressor 
from sklearn.ensemble import RandomForestRegressor,AdaBoostRegressor,GradientBoostingRegressor
from xgboost import XGBRegressor
from dataclasses import dataclass
from src.exception import CustomException
from src.utils import save_object
from sklearn.metrics import r2_score
from src.utils import evaluate_models
from src.logger import logging 

@dataclass
class ModelTrainerConfig:
    trained_model_path = os.path.join("artifacts","model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self,train_data,test_data):
        try:
            logging.info("Train and test input and output split begin")
            x_train,y_train,x_test,y_test = (
                train_data[:,:-1],
                train_data[:,-1],
                test_data[:,:-1],
                test_data[:,-1]
            )
            logging.info("Train and test input and out split complete")
            models = {
                'LR' : LinearRegression(),
                'Ridge' : Ridge(),
                'Lasso' : Lasso(),
                'ElasticNet' : ElasticNet(),
                'K Nearest Regressor' : KNeighborsRegressor(),
                'Decision Tree Regressor' : DecisionTreeRegressor(),
                'SVR' : SVR(),
                'Random Forest Regressor' : RandomForestRegressor(),
                'AdaBoost Regressor' : AdaBoostRegressor(),
                'Gradient Boost Regressor' : GradientBoostingRegressor(),
                'XG Boost Regressor' : XGBRegressor()
            }
            model_param_grids = {
                'LR': {'fit_intercept': [True, False]},
                'Ridge': {'alpha': [0.1, 1.0, 10.0]},
                'Lasso': {'alpha': [0.01, 0.1, 1.0]},
                'ElasticNet': {
                    'alpha': [0.01, 0.1, 1.0],
                    'l1_ratio': [0.2, 0.5, 0.8],
                },
                'K Nearest Regressor': {
                    'n_neighbors': [3, 5],
                    'weights': ['uniform', 'distance'],
                },
                'Decision Tree Regressor': {
                    'max_depth': [None, 10],
                    'min_samples_leaf': [1, 5],
                },
                'SVR': {
                    'C': [0.1, 1.0],
                    'epsilon': [0.1, 0.2],
                },
                'Random Forest Regressor': {
                    'n_estimators': [50, 100],
                    'max_depth': [None, 10],
                },
                'AdaBoost Regressor': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.5, 1.0],
                },
                'Gradient Boost Regressor': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.05, 0.1],
                },
                'XG Boost Regressor': {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 5],
                    'learning_rate': [0.05, 0.1],
                },
            }
            logging.info("Model prepared for training")
            logging.info("Sending for training")
            best_score,best_model_name,best_model = evaluate_models(
                x_train,
                y_train,
                x_test,
                y_test,
                models,
                model_param_grids,
            )
            if best_score < 0.75:
                raise CustomException("No best model found",sys)
            logging.info("Best model evaluated")
            logging.info(f"Model name: {best_model_name}")
            print(f"The best model is {best_model_name} with score: {best_score}")
            logging.info("Saving the model")
            save_object(file_path=self.model_trainer_config.trained_model_path,obj=best_model)
            logging.info("Model Saved")
            return best_score
        except Exception as e:
            raise CustomException(e,sys)