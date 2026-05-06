# Power BI Dashboard Setup Guide

This project is built to seamlessly integrate with enterprise BI tools like Power BI. The machine learning pipeline dynamically scores all customers and assigns them to segments, outputting a final dataset ready for visualization.

## 1. Import the Dataset
1. Open **Power BI Desktop**.
2. Click **Get Data** > **Text/CSV**.
3. Navigate to your project folder and select: `data/processed/power_bi_dataset.csv`.
4. Click **Load** (or **Transform Data** if you wish to format columns).

## 2. Key Fields Available
The dataset contains the raw demographics along with our two Machine Learning outputs:
* **`Customer Segment`**: The unsupervised KMeans cluster (0-3), with friendly labels (e.g., "0 - High Value Targets").
* **`Engagement Probability`**: The supervised XGBoost forecast (0.0 to 1.0) indicating how likely this customer is to engage next quarter.

## 3. Recommended Visualizations (The "EY Level" Dashboard Layout)

### A. Executive KPI Cards (Top Row)
* **Total Customers:** Card visual (Count of `customer_id`).
* **Average Income:** Card visual (Average of `annual_income`).
* **Avg Engagement Probability:** Card visual (Average of `Engagement Probability`, formatted as %).

### B. Segment Analysis (Middle Row)
* **Customer Distribution by Segment:** Donut Chart or Pie Chart. 
  - *Legend*: `Customer Segment`
  - *Values*: Count of `customer_id`
* **Income vs. Probability by Segment:** Scatter Plot.
  - *X Axis*: `annual_income`
  - *Y Axis*: `Engagement Probability`
  - *Legend*: `Customer Segment`

### C. Behavioral Deep Dive (Bottom Row)
* **Engagement by Acquisition Channel:** Clustered Column Chart.
  - *X Axis*: `acquisition_channel`
  - *Y Axis*: Average of `Engagement Probability`
* **Probability Distribution:** Line and Stacked Column Chart or Histogram.
  - Show the volume of customers across different probability buckets (create a grouping in Power BI for `Engagement Probability`).

## 4. DAX Measures for Advanced Analytics (Optional)
To create an "At-Risk Churn" metric, you can add a New Measure in Power BI:
```dax
High Churn Risk Customers = 
CALCULATE(
    COUNT(customer_data[customer_id]), 
    customer_data[Engagement Probability] < 0.4
)
```
You can display this DAX measure as a KPI card to instantly show executives how many customers are at risk of dropping off!
