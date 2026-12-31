import os,sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from dataclasses import dataclass 
from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline 
from src.utils import save_object
from src.exception import CustomException 
from src.logger import logging

@dataclass
class DataTransformationConfig: 
    preprocessor_obj_file_path = os.path.join("artifacts","preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def data_transformer_obj(self):
        '''
            This method is responsible for data transformation
        '''
        try:
            logging.info("Data Transformation started")
            train = pd.read_csv("artifacts/train.csv")
            train.drop(['Main_metering'],inplace=True,axis=1)
            numerical_features = ['Global_active_power', 'Global_reactive_power', 'Voltage','Global_intensity']
            categorical_features = []

            num_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("ohe",OneHotEncoder())
                ]
            )

            logging.info(f"Numerical Features: {numerical_features}")
            logging.info(f"Categorical Features: {categorical_features}")

            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline",num_pipeline,numerical_features),
                    ("cat_pipeline",cat_pipeline,categorical_features)
                ]
            )

            return preprocessor 
        except Exception as e:
            raise CustomException(e,sys)

    def data_transformation(self,train_path,test_path):

        try:
            train_data = pd.read_csv(train_path)
            test_data = pd.read_csv(test_path)
            logging.info("Train and test data read")
            logging.info("Obtaining preprocessor object")
            preprocessor = self.data_transformer_obj()

            input_train_features = train_data.drop(['Main_metering'],axis=1)
            target_train_feature = train_data['Main_metering']
            input_test_features = test_data.drop(['Main_metering'],axis=1)
            target_test_feature = test_data['Main_metering']

            logging.info("Applying preprocessor on train and test data")
            input_train_features = preprocessor.fit_transform(input_train_features)
            input_test_features = preprocessor.transform(input_test_features)

            training_arr = np.c_[input_train_features,np.array(target_train_feature)]
            testing_arr = np.c_[input_test_features,np.array(target_test_feature)]

            logging.info("Preprocessor object saved")

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessor
            )
            return (
                training_arr,
                testing_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e,sys)