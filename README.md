# Fintech Behavior Classifier

Production-style ML service for classifying business-like customer behavior from synthetic fintech transaction patterns.

This project is designed as a public portfolio version of a real fintech analytics problem: identifying customers whose behavior resembles small-business usage while avoiding private banking data, internal schemas, or confidential rules.

## What It Demonstrates

- Synthetic fintech data generation
- Behavioral feature engineering
- Supervised classification with scikit-learn
- Evaluation with accuracy, precision, recall, F1, ROC-AUC, and confusion matrix
- Leakage-control notes for financial ML
- FastAPI `/predict` endpoint
- Dockerized local deployment
- Unit tests for features and API contract

## Architecture

```mermaid
flowchart LR
  A["Synthetic transactions"] --> B["Feature engineering"]
  B --> C["Train classifier"]
  C --> D["Evaluate model"]
  C --> E["Persist model artifact"]
  E --> F["FastAPI /predict"]
  F --> G["JSON response with label and confidence"]
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python -m fintech_behavior_classifier.generate_data --rows 5000 --output data/synthetic_transactions.csv
python -m fintech_behavior_classifier.train --input data/synthetic_transactions.csv --model-output models/model.joblib --metrics-output models/metrics.json
uvicorn fintech_behavior_classifier.api:app --reload
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"monthly_txn_count\":120,\"merchant_category_diversity\":18,\"avg_ticket_size\":42.5,\"night_txn_share\":0.08,\"weekend_txn_share\":0.21,\"cash_inflow_ratio\":0.72,\"b2b_keyword_share\":0.34,\"recurring_supplier_count\":7,\"salary_like_inflow\":0}"
```

## Leakage Controls

The project avoids leakage by:

- Using only behavior available before prediction time.
- Excluding future labels and post-outcome fields.
- Splitting data by customer where repeated observations exist.
- Reporting precision/recall/F1 rather than accuracy alone.
- Keeping target logic separate from feature-generation logic in production use.

## Interview Talking Points

- Accuracy alone is insufficient in banking. Explain false positives, false negatives, precision, recall, and operational cost.
- For production, add drift monitoring, feature validation, model versioning, and human review for high-impact decisions.
- This repo uses synthetic data only and is safe for public GitHub.

