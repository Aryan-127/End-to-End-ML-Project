from src.exception import CustomException
from src.logger import logging 
import os,sys
from sklearn.model_selection import train_test_split 
from dataclasses import dataclass 
import pandas as pd 
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer 

@dataclass 
class DataIngestionConfig:
    train_data_path: str = os.path.join('artifacts','train.csv')
    test_data_path: str = os.path.join('artifacts','test.csv')
    raw_data_path: str = os.path.join('artifacts','raw.csv')

class DataIngestion:
    def __init__(self):
        self.data_ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data ingestion initiated")
        try:
            df = pd.read_csv('notebook/data/final_data.csv')
            logging.info("Data read as dataframe")
            os.makedirs(os.path.dirname(self.data_ingestion_config.train_data_path),exist_ok=True)
            df.to_csv(self.data_ingestion_config.raw_data_path,index=False)
            logging.info("Train Test Split Initiated")
            train_set,test_set = train_test_split(df,test_size=0.3,random_state=21)
            train_set.to_csv(self.data_ingestion_config.train_data_path,index=False)
            test_set.to_csv(self.data_ingestion_config.test_data_path,index=False)
            logging.info("Data ingestion complete")

            return(
                self.data_ingestion_config.train_data_path,
                self.data_ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e,sys)

if __name__ == "__main__":
    obj = DataIngestion()
    train_data,test_data = obj.initiate_data_ingestion() 

    data_transformer = DataTransformation()
    train,test,_=data_transformer.data_transformation(train_data,test_data)

    model_trainer = ModelTrainer()
    model_trainer.initiate_model_trainer(train,test)