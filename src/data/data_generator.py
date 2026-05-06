import pandas as pd
import numpy as np
import os
import yaml
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger("DataGenerator")

class CustomerDataGenerator:
    """Generates synthetic customer behavior data for segmentation and predictive modeling."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.num_samples = self.config["data"]["synthetic_data_size"]
        self.output_path = self.config["data"]["raw_data_path"]
        
    def generate_data(self) -> None:
        """Generates the synthetic dataset and saves it to the raw data path."""
        logger.info(f"Generating synthetic dataset with {self.num_samples} records...")
        np.random.seed(42)
        
        # 1. Base demographics
        customer_ids = [f"CUST_{str(i).zfill(6)}" for i in range(self.num_samples)]
        age = np.random.normal(loc=38, scale=12, size=self.num_samples).astype(int)
        age = np.clip(age, 18, 80)
        
        annual_income = np.random.lognormal(mean=11.2, sigma=0.6, size=self.num_samples)
        annual_income = np.clip(annual_income, 20000, 250000).round(2)
        
        customer_tenure_months = np.random.randint(1, 60, size=self.num_samples)
        
        # 2. Behavioral attributes based on underlying 'segments'
        # We will create implicit segments to make clustering work well later
        # Segments: 
        # 0: High Value, Highly Engaged
        # 1: Low Value, Low Engagement
        # 2: New Customers, Mixed
        # 3: Churn Risks
        
        hidden_segments = np.random.choice([0, 1, 2, 3], size=self.num_samples, p=[0.2, 0.4, 0.25, 0.15])
        
        website_visits_per_month = []
        avg_session_duration_mins = []
        total_purchases = []
        avg_order_value = []
        
        for seg in hidden_segments:
            if seg == 0:
                website_visits_per_month.append(np.random.randint(15, 50))
                avg_session_duration_mins.append(np.random.normal(12, 3))
                total_purchases.append(np.random.randint(5, 25))
                avg_order_value.append(np.random.normal(150, 40))
            elif seg == 1:
                website_visits_per_month.append(np.random.randint(1, 10))
                avg_session_duration_mins.append(np.random.normal(3, 1))
                total_purchases.append(np.random.randint(0, 4))
                avg_order_value.append(np.random.normal(40, 15))
            elif seg == 2:
                website_visits_per_month.append(np.random.randint(5, 20))
                avg_session_duration_mins.append(np.random.normal(7, 2))
                total_purchases.append(np.random.randint(1, 8))
                avg_order_value.append(np.random.normal(80, 25))
            else: # seg == 3
                website_visits_per_month.append(np.random.randint(0, 5))
                avg_session_duration_mins.append(np.random.normal(2, 1))
                total_purchases.append(np.random.randint(0, 2))
                avg_order_value.append(np.random.normal(50, 20))
                
        # 3. Categorical Attributes
        channels = ['Organic Search', 'Paid Social', 'Email Marketing', 'Direct', 'Referral']
        acquisition_channel = np.random.choice(channels, size=self.num_samples, p=[0.3, 0.25, 0.2, 0.15, 0.1])
        
        devices = ['Mobile', 'Desktop', 'Tablet']
        device_preference = np.random.choice(devices, size=self.num_samples, p=[0.6, 0.35, 0.05])
        
        # 4. Target Variable: Engaged Next Quarter (Binary)
        # Probability depends on current behavior
        engagement_prob = (
            np.array(website_visits_per_month) * 0.02 + 
            np.array(total_purchases) * 0.05 + 
            (np.array(avg_session_duration_mins) > 5).astype(int) * 0.1
        )
        engagement_prob = np.clip(engagement_prob, 0.05, 0.95)
        engaged_next_quarter = np.random.binomial(1, engagement_prob)
        
        df = pd.DataFrame({
            "customer_id": customer_ids,
            "age": age,
            "annual_income": annual_income,
            "customer_tenure_months": customer_tenure_months,
            "website_visits_per_month": website_visits_per_month,
            "avg_session_duration_mins": np.clip(avg_session_duration_mins, 1.0, 60.0).round(2),
            "total_purchases": total_purchases,
            "avg_order_value": np.clip(avg_order_value, 5.0, 500.0).round(2),
            "acquisition_channel": acquisition_channel,
            "device_preference": device_preference,
            "engaged_next_quarter": engaged_next_quarter
        })
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        df.to_csv(self.output_path, index=False)
        logger.info(f"Successfully generated data and saved to {self.output_path}")

if __name__ == "__main__":
    generator = CustomerDataGenerator()
    generator.generate_data()
