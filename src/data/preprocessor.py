import pandas as pd
import numpy as np
import yaml
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

from src.utils.logger import get_logger

logger = get_logger("DataPreprocessor")

class DataPreprocessor:
    """Handles data cleaning, scaling, and encoding for modeling pipelines."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.numerical_cols = self.config["features"]["numerical"]
        self.categorical_cols = self.config["features"]["categorical"]
        self.target_col = self.config["features"]["target"]
        
        self.preprocessor_pipeline = self._build_pipeline()
        
    def _build_pipeline(self) -> ColumnTransformer:
        """Constructs the scikit-learn preprocessing pipeline."""
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numerical_cols),
                ('cat', categorical_transformer, self.categorical_cols)
            ])
            
        return preprocessor
        
    def process_data(self) -> tuple:
        """Loads raw data, processes it, and returns features and target."""
        raw_path = self.config["data"]["raw_data_path"]
        
        if not os.path.exists(raw_path):
            logger.error(f"Raw data file not found at {raw_path}")
            raise FileNotFoundError(f"Raw data file not found at {raw_path}")
            
        logger.info(f"Loading data from {raw_path}")
        df = pd.read_csv(raw_path)
        
        X = df.drop(columns=[self.target_col, "customer_id"])
        y = df[self.target_col]
        
        logger.info("Fitting and transforming data pipeline...")
        X_processed = self.preprocessor_pipeline.fit_transform(X)
        
        # Get feature names after one hot encoding
        cat_features = self.preprocessor_pipeline.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(self.categorical_cols)
        feature_names = self.numerical_cols + list(cat_features)
        
        X_processed_df = pd.DataFrame(X_processed, columns=feature_names)
        
        # Save preprocessor artifact for inference
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.preprocessor_pipeline, "models/preprocessor.joblib")
        logger.info("Saved preprocessor pipeline to models/preprocessor.joblib")
        
        return X_processed_df, y
