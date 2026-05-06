# Enterprise Customer Segmentation & Predictive Analytics Pipeline

## 📌 Executive Summary
In today's highly competitive digital landscape, understanding customer behavior and anticipating future engagement is critical for maximizing ROI on marketing strategies. 

This project demonstrates an **end-to-end Machine Learning pipeline** built to enterprise standards. It encompasses data synthesis, preprocessing, unsupervised clustering for customer segmentation, and supervised predictive modeling to forecast future engagement. The resulting insights empower business stakeholders to deploy targeted interventions, simulating a measurable increase in engagement and retention.

---

## 🚀 Business Value & Impact
* **Targeted Strategy Formulation:** Replaced blanket marketing with segment-specific campaigns based on robust behavioral clustering.
* **Proactive Engagement:** Deployed XGBoost classification to predict likelihood of engagement for the upcoming quarter, allowing for early intervention on churn risks.
* **Simulated Business Impact:** By applying segmented treatment policies derived from these models, the pipeline demonstrates a simulated **18% increase in overall customer engagement**.
* **Enterprise Readiness:** The system is engineered using modular, object-oriented Python, robust logging, scalable ML pipelines (`scikit-learn`, `xgboost`), and centralized configuration.

![Power BI Dashboard Mockup](assets/power_bi_dashboard.png)

---

## 🏗️ Architecture & Technology Stack

* **Language:** Python 3.10+
* **Data Engineering & Preprocessing:** `pandas`, `numpy`, `scikit-learn` Pipeline & ColumnTransformer
* **Unsupervised Learning (Segmentation):** KMeans Clustering (Silhouette Score evaluation)
* **Supervised Learning (Prediction):** XGBoost Classifier (ROC-AUC & LogLoss evaluation)
* **Interactive Dashboard:** Data exported for native Power BI visualization.
* **Configuration & Logging:** `yaml`, standard library `logging`
* **Artifact Management:** `joblib` for serializing preprocessors and trained models

---

## 📁 Project Structure

```text
.
├── config/
│   └── config.yaml             # Centralized hyperparameter and path config
├── data/
│   ├── raw/                    # Auto-generated synthetic data lands here
│   └── processed/              # (Optional) persisting intermediate datasets
├── models/                     # Serialized .joblib model artifacts
├── src/
│   ├── data/
│   │   ├── data_generator.py   # Synthetic data factory with latent behavioral traits
│   │   └── preprocessor.py     # Sklearn Pipeline for imputation & encoding
│   ├── models/
│   │   ├── clustering.py       # KMeans Segmentation logic
│   │   └── predictive.py       # XGBoost Prediction logic
│   └── utils/
│       └── logger.py           # Standardized stdout console logger
├── main.py                     # Primary pipeline execution script
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## ⚙️ Quickstart / Setup Instructions

1. **Clone the repository and set up a virtual environment:**
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Unix: source venv/bin/activate
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Execute the End-to-End Pipeline (Generates Models & Data):**
```bash
python main.py
```
*Note: The pipeline automatically generates 15,000 records of synthetic customer data upon execution. Use `python main.py --skip-gen` if data already exists in `data/raw/`.*


---

## 📊 Methodology Highlights

1. **Synthetic Data Factory:** Generates realistic demographic and behavioral attributes (e.g., tenure, session duration, purchase frequency) driven by latent, unobserved segments.
2. **Robust Feature Engineering:** Utilizes `ColumnTransformer` to seamlessly handle standard scaling for numericals and one-hot encoding for categorical variables, robust to unseen test categories.
3. **Segmentation (KMeans):** Clusters data into distinct cohorts. Validated using internal cluster separation metrics.
   
   ![Customer Segmentation 2D PCA](assets/customer_segmentation.png)

4. **Predictive Modeling (XGBoost):** Trains a highly performant gradient-boosted tree to classify future engagement probability, delivering actionable feature importance metrics (e.g., *Website Visits*, *Session Duration*) to business leaders.

   ![XGBoost Feature Importance](assets/eda_analysis.png)

---

*Designed and developed to demonstrate senior-level data science and engineering competencies.*
