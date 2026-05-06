import pandas as pd
import numpy as np
import yaml
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import xgboost as xgb

from src.utils.logger import get_logger

logger = get_logger("PredictiveModel")

class EngagementPredictor:
    """Predictive model for forecasting customer engagement."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.test_size = self.config["modeling"]["predictive"]["test_size"]
        self.random_state = self.config["modeling"]["predictive"]["random_state"]
        
        # Using XGBoost for enterprise-grade performance
        self.model = xgb.XGBClassifier(
            n_estimators=self.config["modeling"]["predictive"]["n_estimators"],
            max_depth=self.config["modeling"]["predictive"]["max_depth"],
            learning_rate=self.config["modeling"]["predictive"]["learning_rate"],
            random_state=self.random_state,
            eval_metric="logloss"
        )
        
    def train_evaluate(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Trains the predictive model and evaluates performance.
        
        Args:
            X (pd.DataFrame): Processed feature matrix.
            y (pd.Series): Target labels.
        """
        logger.info("Splitting data into train and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        logger.info("Training XGBoost classification model...")
        self.model.fit(X_train, y_train)
        
        logger.info("Evaluating model performance...")
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        logger.info(f"Model Evaluation Results:\nAccuracy: {accuracy:.4f}\nROC AUC: {roc_auc:.4f}")
        logger.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Save model
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model, "models/xgboost_engagement_model.joblib")
        logger.info("Saved predictive model to models/xgboost_engagement_model.joblib")
        
        # Feature Importance Analysis
        self._analyze_feature_importance(X_train.columns)

    def _analyze_feature_importance(self, feature_names: list) -> None:
        """Logs top features driving the predictions."""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        logger.info("Top 5 Drivers of Customer Engagement:")
        for f in range(5):
            logger.info(f"{f + 1}. {feature_names[indices[f]]} ({importances[indices[f]]:.4f})")
