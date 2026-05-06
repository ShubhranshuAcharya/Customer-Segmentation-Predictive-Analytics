import sys
import os
import argparse
from src.utils.logger import get_logger
from src.data.data_generator import CustomerDataGenerator
from src.data.preprocessor import DataPreprocessor
from src.models.clustering import CustomerSegmenter
from src.models.predictive import EngagementPredictor

logger = get_logger("MainPipeline")

def main(run_generation=True):
    logger.info("Starting Customer Segmentation & Predictive Analytics Pipeline...")
    
    # 1. Data Generation
    if run_generation:
        logger.info("--- Phase 1: Data Generation ---")
        generator = CustomerDataGenerator()
        generator.generate_data()
    else:
        logger.info("--- Phase 1: Data Generation (Skipped) ---")

    # 2. Data Preprocessing
    logger.info("--- Phase 2: Data Preprocessing ---")
    preprocessor = DataPreprocessor()
    try:
        X, y = preprocessor.process_data()
    except FileNotFoundError as e:
        logger.error("Data pipeline failed to find raw data. Please run with generation enabled.")
        sys.exit(1)

    # 3. Clustering & Segmentation
    logger.info("--- Phase 3: Customer Segmentation ---")
    segmenter = CustomerSegmenter()
    cluster_labels = segmenter.train_predict(X)
    
    # Optional: Attach segments back to features for predictive modeling 
    # (Commented out to keep target prediction strictly on original behavior for this scope)
    # X['customer_segment'] = cluster_labels
    
    # 4. Predictive Analytics
    logger.info("--- Phase 4: Engagement Prediction ---")
    predictor = EngagementPredictor()
    predictor.train_evaluate(X, y)
    
    logger.info("Pipeline Execution Completed Successfully.")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Enterprise Data Pipeline")
    parser.add_argument('--skip-gen', action='store_true', help="Skip synthetic data generation phase")
    args = parser.parse_args()
    
    # Run the main process
    main(run_generation=not args.skip_gen)
