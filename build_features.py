
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

SUBSCRIBER_FILE = Path("data/clean/subscribers.csv")
RECHARGE_FILE = Path("data/clean/recharges.csv")
OUTPUT_FILE = Path("data/clean/model_features.csv")

OBSERVATION_START = "2025-10-01"
OBSERVATION_END = "2026-03-31"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBER_FILE)
recharges = pd.read_csv(RECHARGE_FILE)

print("SOURCE DATA")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)


# --------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "recharge_count_6m",
    "failed_recharges_6m",
    "avg_successful_recharge_amount_6m"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

target = "churned"

required_subscriber_columns = (
    ["subscriber_id", target]
    + numeric_features[:9]
    + categorical_features
)

required_recharge_columns = [
    "subscriber_id",
    "recharge_date",
    "amount_inr",
    "status"
]

for column in required_subscriber_columns:
    if column not in subscribers.columns:
        raise ValueError(f"Missing subscriber column: {column}")

for column in required_recharge_columns:
    if column not in recharges.columns:
        raise ValueError(f"Missing recharge column: {column}")


# --------------------------------------------------
# FILTER SIX-MONTH RECHARGE OBSERVATION WINDOW
# --------------------------------------------------

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges = recharges[
    (recharges["recharge_date"] >= OBSERVATION_START)
    & (recharges["recharge_date"] < OBSERVATION_END)
].copy()

print("\nRECHARGE OBSERVATION WINDOW")
print("Start:", OBSERVATION_START)
print("End:", "2026-03-30")
print("Transactions:", len(recharges))


# --------------------------------------------------
# CREATE RECHARGE AGGREGATIONS
# --------------------------------------------------

recharge_features = (
    recharges.groupby("subscriber_id")
    .agg(
        recharge_count_6m=("recharge_id", "count"),
        failed_recharges_6m=(
            "status",
            lambda values: (values == "failed").sum()
        ),
        avg_successful_recharge_amount_6m=(
            "amount_inr",
            lambda amounts: amounts[
                recharges.loc[amounts.index, "status"] == "success"
            ].mean()
        )
    )
    .reset_index()
)

print("\nRECHARGE FEATURES CREATED")
print("Subscribers with recharge records:", len(recharge_features))


# --------------------------------------------------
# MERGE WITH SUBSCRIBER DATA
# --------------------------------------------------

features = subscribers[
    ["subscriber_id"]
    + numeric_features[:9]
    + categorical_features
    + [target]
].merge(
    recharge_features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# No recharge records means zero transactions and zero failures.
features["recharge_count_6m"] = (
    features["recharge_count_6m"].fillna(0)
)

features["failed_recharges_6m"] = (
    features["failed_recharges_6m"].fillna(0)
)


# --------------------------------------------------
# FEATURE ORDER
# --------------------------------------------------

feature_columns = numeric_features + categorical_features

features = features[
    ["subscriber_id"] + feature_columns + [target]
]


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

assert len(features) == 2400
assert features["subscriber_id"].nunique() == 2400
assert features[target].isin([0, 1]).all()

assert len(numeric_features) == 12
assert len(categorical_features) == 4

assert "closure_request_logged" not in features.columns
assert "next_cycle_recharge_inr" not in features.columns

assert features[["recharge_count_6m", "failed_recharges_6m"]].isna().sum().sum() == 0

print("\nFEATURE VALIDATION")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total model features:", len(feature_columns))
print("Subscriber records:", len(features))

print("\nMISSING VALUES IN MODEL FEATURES")
missing = features[feature_columns].isnull().sum()
print(missing[missing > 0])

print("\nTARGET DISTRIBUTION")
print(features[target].value_counts().sort_index())

print("\nFEATURE DATASET SHAPE:", features.shape)


# --------------------------------------------------
# SAVE FEATURE DATASET
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE DATASET SAVED")
print(OUTPUT_FILE)

print("\nAll feature engineering validations passed.")
