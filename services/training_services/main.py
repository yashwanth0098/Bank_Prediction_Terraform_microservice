from services.training_services.source.exception.exception import BankException
from services.training_services.source.entity.config import DataIngestionConfig, DataValidationConfig, DataTransformationConfig, ModelTrainerConfig
from services.training_services.source.entity.artifacts import DataIngestionArtifact
import pandas as pd
import sys
from services.training_services.source.logging.logging import logging
from services.training_services.source.component.data_ingestion import DataIngestion
from services.training_services.source.entity.config import TrainingPipelineConfig
from services.training_services.source.component.data_validation import DataValidation
from services.training_services.source.component.data_transformation import DataTransformation
from services.training_services.source.component.model_trainer import ModelTrainer





if __name__=="__main__":
    try:
        trainingpipelineconfig= TrainingPipelineConfig()
        data_ingestion_config= DataIngestionConfig(trainingpipelineconfig)
        dataingestion= DataIngestion(data_ingestion_config)
        logging.info("Exporting the data from source to feature store")
        dataingestionartifact=dataingestion.initiate_data_ingestion()
        print(dataingestionartifact)
        logging.info("Data Ingestion Completed")
    
        data_validation_config= DataValidationConfig(trainingpipelineconfig)
        data_validation= DataValidation(data_validation_config,data_ingestion_config)
        logging.info("Data Starting data validation")
        data_validationartifact=data_validation.initiate_data_validation()
        print(data_validationartifact)
        logging.info("Data Validation Completed")

        data_transformation_config= DataTransformationConfig(trainingpipelineconfig)
        data_transformation= DataTransformation(data_transformation_config,data_validationartifact)
        logging.info("Data Starting data transformation")
        data_transformationartifact=data_transformation.initiate_data_transformation()
        print(data_transformationartifact)
        logging.info("Data Transformation Completed")
    
        modeltrainer_config=ModelTrainerConfig(trainingpipelineconfig)
        modeltrainer=ModelTrainer(modeltrainer_config,data_transformationartifact)
        modeltrainerartifact=modeltrainer.initiate_model_trainer()
        print(modeltrainerartifact)
        logging.info("Model Training Completed")
    
    
    except Exception as e:
        raise BankException(e, sys)