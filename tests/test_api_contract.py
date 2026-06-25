from pathlib import Path

from fastapi.testclient import TestClient

from fintech_behavior_classifier import api
from fintech_behavior_classifier.generate_data import build_dataset
from fintech_behavior_classifier.train import train_model


def test_predict_contract(tmp_path, monkeypatch):
    data_path = tmp_path / "synthetic.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    build_dataset(rows=600).to_csv(data_path, index=False)
    train_model(Path(data_path), Path(model_path), Path(metrics_path))
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    api.load_model.cache_clear()

    client = TestClient(api.app)
    response = client.post(
        "/predict",
        json={
            "monthly_txn_count": 120,
            "merchant_category_diversity": 18,
            "avg_ticket_size": 42.5,
            "night_txn_share": 0.08,
            "weekend_txn_share": 0.21,
            "cash_inflow_ratio": 0.72,
            "b2b_keyword_share": 0.34,
            "recurring_supplier_count": 7,
            "salary_like_inflow": 0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"business_like", "confidence", "model_version"}
    assert 0 <= body["confidence"] <= 1

