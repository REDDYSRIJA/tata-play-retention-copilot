
import pandas as pd
from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

REVENUE_FILE = Path("outputs/revenue_at_risk.csv")
FEATURE_FILE = Path("data/clean/model_features.csv")
SUBSCRIBER_FILE = Path("data/clean/subscribers.csv")

OUTPUT_FILE = Path("outputs/retention_priority.csv")

# Use the threshold selected during churn model training.
CHURN_THRESHOLD = 0.34

OUTPUT_FILE.parent.mkdir(exist_ok=True)


# ==================================================
# 2. LOAD DATA
# ==================================================

revenue = pd.read_csv(REVENUE_FILE)
features = pd.read_csv(FEATURE_FILE)
subscribers = pd.read_csv(SUBSCRIBER_FILE)

print("SOURCE DATA")
print("Revenue risk:", revenue.shape)
print("Features:", features.shape)
print("Subscribers:", subscribers.shape)


# ==================================================
# 3. SELECT REQUIRED COLUMNS
# ==================================================

feature_columns = [
    "subscriber_id",
    "tenure_months",
    "failed_recharges_6m"
]

subscriber_columns = [
    "subscriber_id",
    "closure_request_logged"
]

features = features[feature_columns].copy()

subscribers = subscribers[subscriber_columns].copy()


# ==================================================
# 4. MERGE DATASETS
# ==================================================

priority = revenue.merge(
    features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

priority = priority.merge(
    subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert len(priority) == len(revenue)
assert priority["subscriber_id"].is_unique


# ==================================================
# 5. ASSIGN CHURN RISK BAND
# ==================================================

priority["risk_band"] = (
    priority["churn_probability"]
    .ge(CHURN_THRESHOLD)
    .map({
        True: "High",
        False: "Low"
    })
)

priority["closure_request_logged"] = (
    priority["closure_request_logged"]
    .fillna("No")
    .astype(str)
    .str.strip()
    .str.title()
)

priority["has_requested_closure"] = (
    priority["closure_request_logged"] == "Yes"
)


# ==================================================
# 6. DETERMINE RETENTION PRIORITY
# ==================================================

priority["retention_qualifier"] = (
    (priority["risk_band"] == "High")
    | priority["has_requested_closure"]
)

priority["priority_level"] = "Normal"

priority.loc[
    priority["retention_qualifier"],
    "priority_level"
] = "Retention Review"

priority.loc[
    priority["risk_band"] == "High",
    "priority_level"
] = "High Priority"

priority.loc[
    priority["has_requested_closure"],
    "priority_level"
] = "High Priority"


# ==================================================
# 7. RECOMMEND POLICY-BASED ACTIONS
# ==================================================

def recommend_action(row):

    # High risk with 3 or more failed recharges:
    # special policy rule takes precedence.

    if (
        row["risk_band"] == "High"
        and row["failed_recharges_6m"] >= 3
    ):

        return (
            "Auto-renew setup call and "
            "7-day grace extension"
        )

    # High risk with tenure >= 12 months.

    if (
        row["risk_band"] == "High"
        and row["tenure_months"] >= 12
    ):

        return (
            "15% loyalty discount on "
            "the next three recharges"
        )

    # High risk with tenure < 12 months.

    if row["risk_band"] == "High":

        return "Free add-on pack for 2 months"

    # Closure request without high churn risk:
    # policy allows retention consideration,
    # but does not define a specific automatic offer.

    if row["has_requested_closure"]:

        return (
            "Retention desk review required "
            "for closure request"
        )

    return "No retention action required"


priority["recommended_action"] = priority.apply(
    recommend_action,
    axis=1
)


# ==================================================
# 8. OFFER ELIGIBILITY CHECK
# ==================================================

# Previous accepted-offer history is not present
# in the supplied datasets.

priority["previous_offer_within_180_days"] = (
    "Unknown"
)

priority["offer_eligibility"] = (
    "Pending 180-day offer-history verification"
)

priority.loc[
    ~priority["retention_qualifier"],
    "offer_eligibility"
] = "Not eligible - no high risk or closure request"


# ==================================================
# 9. PRIORITY SCORE
# ==================================================

priority["priority_score"] = (
    priority["churn_probability"] * 100
)

priority.loc[
    priority["has_requested_closure"],
    "priority_score"
] += 10

priority["priority_score"] = (
    priority["priority_score"].round(2)
)


# ==================================================
# 10. SELECT OUTPUT COLUMNS
# ==================================================

output_columns = [

    "subscriber_id",

    "risk_band",

    "churn_probability",

    "predicted_churn",

    "priority_level",

    "priority_score",

    "tenure_months",

    "failed_recharges_6m",

    "closure_request_logged",

    "has_requested_closure",

    "retention_qualifier",

    "recommended_action",

    "previous_offer_within_180_days",

    "offer_eligibility",

    "predicted_next_cycle_recharge_inr",

    "expected_revenue_at_risk_inr"

]

priority = priority[output_columns].copy()


# ==================================================
# 11. SORT AND SAVE
# ==================================================

priority = priority.sort_values(
    by=["retention_qualifier", "priority_score"],
    ascending=[False, False]
)

priority.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# 12. VALIDATION AND REPORT
# ==================================================

print("\nRETENTION PRIORITY SUMMARY")

print("Total test subscribers:", len(priority))

print(
    "\nRisk band distribution:"
)

print(
    priority["risk_band"].value_counts()
)

print(
    "\nRetention-qualified subscribers:",
    priority["retention_qualifier"].sum()
)

print(
    "\nRecommended actions:"
)

print(
    priority["recommended_action"].value_counts()
)

print(
    "\nOffer eligibility:"
)

print(
    priority["offer_eligibility"].value_counts()
)

print("\nTOP 10 RETENTION PRIORITIES")

print(
    priority.head(10).to_string(index=False)
)

print("\nOUTPUT FILE:", OUTPUT_FILE)

assert priority["subscriber_id"].is_unique
assert len(priority) == len(revenue)

print("\nALL RETENTION PRIORITY VALIDATIONS PASSED.")
