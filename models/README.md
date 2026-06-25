# Models

Model artifacts and metrics are generated locally:

```bash
python -m fintech_behavior_classifier.train --input data/synthetic_transactions.csv --model-output models/model.joblib --metrics-output models/metrics.json
```

Do not commit private production model artifacts.

