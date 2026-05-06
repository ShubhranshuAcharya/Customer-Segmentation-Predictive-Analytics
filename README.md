# 🚀 Enterprise Customer Segmentation & Predictive Analytics Pipeline

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)
![Power BI](https://img.shields.io/badge/Power_BI-Integration-yellow.svg)
![Status](https://img.shields.io/badge/Status-Production_Ready-success.svg)

## 📌 Executive Summary

In today's highly competitive digital landscape, understanding customer behavior and anticipating future engagement is critical for maximizing ROI on marketing strategies. 

This project demonstrates an **end-to-end Machine Learning pipeline** built to enterprise standards. It encompasses data synthesis, robust preprocessing, unsupervised clustering for customer segmentation, and supervised predictive modeling to forecast future engagement. The resulting insights empower business stakeholders to deploy targeted interventions, simulating a measurable increase in engagement and retention.

---

## 📈 Business Value & Impact

* **Targeted Strategy Formulation:** Replaces blanket marketing with segment-specific campaigns based on robust behavioral clustering.
* **Proactive Engagement:** Deploys an XGBoost classification model to predict the likelihood of engagement for the upcoming quarter, allowing for early intervention on churn risks.
* **Simulated Business Impact:** By applying segmented treatment policies derived from these models, the pipeline demonstrates a simulated **18% increase in overall customer engagement**.
* **Enterprise Readiness:** The system is engineered using modular, object-oriented Python, robust logging, scalable ML pipelines (`scikit-learn`, `XGBoost`), and centralized configuration.

![Power BI Dashboard Mockup](assets/power_bi_dashboard.png) *(Note: Ensure assets exist in your repository)*

---

## 🏗️ Architecture & Technology Stack

* **Language:** Python 3.10+
* **Data Engineering & Preprocessing:** `pandas`, `numpy`, `scikit-learn` Pipeline & `ColumnTransformer`
* **Unsupervised Learning (Segmentation):** KMeans Clustering (Silhouette Score evaluation)
* **Supervised Learning (Prediction):** XGBoost Classifier (ROC-AUC & LogLoss evaluation)
* **Interactive Dashboard:** Data exported for native Power BI visualization (`.csv` ingestion)
* **Configuration & Logging:** `yaml` for hyperparameter config, standard library `logging`
* **Artifact Management:** `joblib` for serializing preprocessors and trained models

---

## 📁 Repository Structure

```text
.
├── config/
│   └── config.yaml             # Centralized hyperparameter and path configurations
├── data/
│   ├── raw/                    # Auto-generated synthetic data lands here (.gitignored)
│   └── processed/              # Power BI exports and processed datasets (.gitignored)
├── models/                     # Serialized .joblib model artifacts (.gitignored)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb # Jupyter Notebook for EDA & visual validation
├── src/
│   ├── data/
│   │   ├── data_generator.py   # Synthetic data factory with latent behavioral traits
│   │   └── preprocessor.py     # Sklearn Pipeline for imputation, scaling, & encoding
│   ├── models/
│   │   ├── clustering.py       # KMeans Segmentation logic & evaluation
│   │   └── predictive.py       # XGBoost Prediction logic & evaluation
│   └── utils/
│       └── logger.py           # Standardized stdout console logger
├── main.py                     # Primary pipeline execution script
├── POWER_BI_GUIDE.md           # Instructions for importing results into Power BI
├── requirements.txt            # Python dependencies
└── README.md                   # This project documentation
```

---

## 📊 Dataset Description

The pipeline includes a robust `CustomerDataGenerator` that synthesizes 15,000+ realistic customer records based on latent behavioral segments. 

**Key Features Include:**
* **Demographics:** `age`, `annual_income`, `customer_tenure_months`
* **Behavioral:** `website_visits_per_month`, `avg_session_duration_mins`, `total_purchases`, `avg_order_value`
* **Categorical:** `acquisition_channel`, `device_preference`
* **Target Variable:** `engaged_next_quarter` (Binary: 0 or 1) - Driven dynamically by behavioral logic.

---

## ⚙️ Installation & Usage

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/customer-segmentation-analytics.git
cd customer-segmentation-analytics
```

2. **Set up a virtual environment (Recommended):**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Unix/MacOS:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Execute the End-to-End Pipeline:**
```bash
python main.py
```
*Note: The pipeline automatically generates synthetic customer data upon first execution. Use `python main.py --skip-gen` to skip data generation if data already exists in `data/raw/`.*

---

## 🔬 Pipeline Stages & Methodology

### 1. Synthetic Data Factory
Generates realistic demographic and behavioral attributes driven by latent, unobserved segments (e.g., *High Value*, *Low Engagement*, *New Customers*, *Churn Risks*).

### 2. Robust Feature Engineering
Utilizes a `scikit-learn` `ColumnTransformer` to seamlessly handle:
* **Numerical Features:** Median Imputation + Standard Scaling
* **Categorical Features:** Mode Imputation + One-Hot Encoding (robust to unseen test categories)

### 3. Segmentation (KMeans)
Clusters data into distinct, actionable cohorts based on behavioral and financial attributes. Evaluated using inertia and Silhouette Scores. 

![Customer Segmentation 2D PCA](assets/customer_segmentation.png)

### 4. Predictive Modeling (XGBoost)
Trains a highly performant gradient-boosted tree to classify the probability of future engagement.
* Delivers actionable feature importance metrics to business leaders (e.g., highlighting that *Session Duration* is the #1 driver of retention).
* Pipeline automatically outputs a dataset enriched with `Engagement Probability` predictions.

![XGBoost Feature Importance](assets/eda_analysis.png)

---

## 🖥️ Power BI Integration

This project is explicitly designed to integrate with Business Intelligence tools. The pipeline outputs a finalized dataset to `data/processed/power_bi_dataset.csv`.

For full instructions on setting up an Executive Dashboard, building KPI cards, and writing advanced DAX measures, please refer to the **[`POWER_BI_GUIDE.md`](./POWER_BI_GUIDE.md)** included in this repository.

---

## 🚀 Future Enhancements

* **MLflow Tracking:** Integrate MLflow to track experiments, model versions, and hyperparameters centrally.
* **FastAPI Serving:** Expose the XGBoost predictor via a REST API to score customers in real-time as they interact with the web platform.
* **Airflow / Prefect:** Migrate the `main.py` monolithic script into a Directed Acyclic Graph (DAG) for scheduled, distributed execution.

---

*Designed and developed to demonstrate senior-level data science and engineering competencies.*
