from __future__ import annotations

import os
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import FEATURE_COLUMNS


class BehaviorFeatures(BaseModel):
    monthly_txn_count: int = Field(ge=0)
    merchant_category_diversity: int = Field(ge=0)
    avg_ticket_size: float = Field(ge=0)
    night_txn_share: float = Field(ge=0, le=1)
    weekend_txn_share: float = Field(ge=0, le=1)
    cash_inflow_ratio: float = Field(ge=0, le=1)
    b2b_keyword_share: float = Field(ge=0, le=1)
    recurring_supplier_count: int = Field(ge=0)
    salary_like_inflow: int = Field(ge=0, le=1)


class Prediction(BaseModel):
    business_like: bool
    confidence: float
    model_version: str


@lru_cache(maxsize=1)
def load_model():
    model_path = os.getenv("MODEL_PATH", "models/model.joblib")
    return joblib.load(model_path)


app = FastAPI(title="Fintech Behavior Classifier", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(features: BehaviorFeatures) -> Prediction:
    payload = pd.DataFrame([[getattr(features, name) for name in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    model = load_model()
    probability = float(model.predict_proba(payload)[0, 1])
    return Prediction(
        business_like=probability >= 0.5,
        confidence=round(probability, 4),
        model_version="synthetic-rf-v0.1",
    )

