from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_dataset(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent_business = rng.binomial(1, 0.24, rows)
    noisy_segment = rng.binomial(1, 0.10, rows)
    business_like = np.where(noisy_segment == 1, 1 - latent_business, latent_business)

    monthly_txn_count = np.where(
        latent_business == 1,
        rng.normal(112, 45, rows),
        rng.normal(58, 32, rows),
    ).clip(3, 240)
    merchant_category_diversity = np.where(
        latent_business == 1,
        rng.normal(15, 6, rows),
        rng.normal(8, 4, rows),
    ).clip(1, 35)
    avg_ticket_size = np.where(
        latent_business == 1,
        rng.normal(42, 22, rows),
        rng.normal(31, 18, rows),
    ).clip(2, 180)
    night_txn_share = rng.beta(2, 16, rows)
    weekend_txn_share = np.where(
        latent_business == 1,
        rng.beta(3, 10, rows),
        rng.beta(2, 8, rows),
    )
    cash_inflow_ratio = np.where(
        latent_business == 1,
        rng.beta(6, 4, rows),
        rng.beta(4, 5, rows),
    )
    b2b_keyword_share = np.where(
        latent_business == 1,
        rng.beta(4, 9, rows),
        rng.beta(2, 15, rows),
    )
    recurring_supplier_count = np.where(
        latent_business == 1,
        rng.poisson(4, rows),
        rng.poisson(2, rows),
    )
    salary_like_inflow = np.where(
        latent_business == 1,
        rng.binomial(1, 0.28, rows),
        rng.binomial(1, 0.62, rows),
    )

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(rows)],
            "monthly_txn_count": monthly_txn_count.round().astype(int),
            "merchant_category_diversity": merchant_category_diversity.round().astype(int),
            "avg_ticket_size": avg_ticket_size.round(2),
            "night_txn_share": night_txn_share.round(4),
            "weekend_txn_share": weekend_txn_share.round(4),
            "cash_inflow_ratio": cash_inflow_ratio.round(4),
            "b2b_keyword_share": b2b_keyword_share.round(4),
            "recurring_supplier_count": recurring_supplier_count.astype(int),
            "salary_like_inflow": salary_like_inflow.astype(int),
            "business_like": business_like.astype(int),
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_transactions.csv"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_dataset(args.rows, args.seed).to_csv(args.output, index=False)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
