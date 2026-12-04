
# Customer Churn Prediction

## Project Overview

This project develops an end-to-end machine learning system
to predict customer churn for a telecommunications company.

It includes data preprocessing, model training, model evaluation,
a FastAPI prediction service, performance benchmarking,
and PSI-based data drift monitoring.

## Machine Learning Model

Selected model: Logistic Regression

Decision threshold: 0.5397

Test dataset results:

| Metric | Result |
|---|---:|
| Accuracy | 0.7625 |
| Precision | 0.5385 |
| Recall | 0.7473 |
| F1 Score | 0.6259 |
| PR-AUC | 0.6586 |
| ROC-AUC | 0.8446 |

## API Performance

Benchmark conducted using 200 requests.

| Metric | Result |
|---|---:|
| Successful requests | 200 |
| Failed requests | 0 |
| P50 latency | 9.14 ms |
| P95 latency | 15.80 ms |
| P99 latency | 25.90 ms |
| Average latency | 11.10 ms |

These measurements were obtained in Google Colab.

## Data Drift Monitoring

Population Stability Index (PSI) was used to monitor
the MonthlyCharges feature.

| Dataset | PSI | Result |
|---|---:|---|
| Actual test data | 0.0166 | Stable |
| Simulated drift data | 0.8778 | Significant drift |

## Project Structure

```text
customer-churn-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── churn_prediction.ipynb
├── artifacts/
│   └── churn_model.joblib
├── serving/
│   └── app.py
└── monitoring/
    └── drift_monitoring_strategy.txt
