import pandas as pd
import numpy as np
import yaml
import os
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.utils.logger import get_logger

logger = get_logger("ClusteringModel")

class CustomerSegmenter:
    """Clustering model for customer segmentation based on behavioral data."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.n_clusters = self.config["modeling"]["clustering"]["n_clusters"]
        self.random_state = self.config["modeling"]["clustering"]["random_state"]
        self.model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init='auto')
        
    def train_predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Trains the KMeans model and returns cluster labels.
        
        Args:
            X (pd.DataFrame): Processed feature matrix.
            
        Returns:
            pd.Series: Cluster assignments.
        """
        logger.info(f"Training KMeans clustering model with {self.n_clusters} clusters...")
        
        cluster_labels = self.model.fit_predict(X)
        
        # Calculate silhouette score for cluster quality
        score = silhouette_score(X, cluster_labels)
        logger.info(f"KMeans Model trained successfully. Silhouette Score: {score:.3f}")
        
        # Save model
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model, "models/kmeans_model.joblib")
        logger.info("Saved KMeans model to models/kmeans_model.joblib")
        
        return cluster_labels
