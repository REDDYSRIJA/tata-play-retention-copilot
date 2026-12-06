
import json
from pathlib import Path

import pandas as pd


def test_retention_briefs():
    path = Path("outputs/retention_briefs.jsonl")

    assert path.exists(), "Retention briefs file is missing."

    with path.open(encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(records) == 252
    assert len({
        record["subscriber_id"]
        for record in records
    }) == 252

    assert all(
        record["risk_band"] == "High"
        for record in records
    )

    assert all(
        record["policy_validated"] is True
        for record in records
    )


def test_clean_subscriber_data():
    path = Path("data/clean/subscribers.csv")

    assert path.exists(), "Clean subscriber data is missing."

    data = pd.read_csv(path)

    assert len(data) == 2400
    assert data["subscriber_id"].nunique() == 2400


def test_churn_model_exists():
    assert Path("outputs/churn_model.joblib").exists()


def test_revenue_at_risk_exists():
    path = Path("outputs/revenue_at_risk.csv")

    assert path.exists()

    data = pd.read_csv(path)

    assert len(data) == 480
    assert data["subscriber_id"].nunique() == 480
