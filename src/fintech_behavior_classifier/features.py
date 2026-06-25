from __future__ import annotations

FEATURE_COLUMNS = [
    "monthly_txn_count",
    "merchant_category_diversity",
    "avg_ticket_size",
    "night_txn_share",
    "weekend_txn_share",
    "cash_inflow_ratio",
    "b2b_keyword_share",
    "recurring_supplier_count",
    "salary_like_inflow",
]


def validate_feature_payload(payload: dict) -> dict:
    missing = [name for name in FEATURE_COLUMNS if name not in payload]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    return {name: float(payload[name]) for name in FEATURE_COLUMNS}

