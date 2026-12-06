
import joblib
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# LOAD SAVED K-MEANS MODEL
# --------------------------------------------------

MODEL_FILE = Path("outputs/kmeans_model.joblib")

artifact = joblib.load(MODEL_FILE)

preprocessor = artifact["preprocessor"]
kmeans = artifact["kmeans"]

numeric_features = artifact["numeric_features"]
categorical_features = artifact["categorical_features"]

print("Loaded K-Means model successfully.")
print("Selected K:", artifact["selected_k"])


# --------------------------------------------------
# CREATE A NEW SUBSCRIBER
# --------------------------------------------------

new_subscriber = pd.DataFrame([
    {
        "tenure_months": 24,
        "age": 28,
        "add_on_count": 2,
        "monthly_recharge_inr": 599,
        "hours_watched_per_week": 20,
        "hd_hours_per_week": 12,
        "sports_hours_per_week": 5,
        "channels_watched": 120,
        "support_calls_90d": 2,
        "recharge_count_6m": 6,
        "failed_recharges_6m": 1,
        "avg_successful_recharge_amount_6m": 599,
        "city": "Bengaluru",
        "plan_id": "P04",
        "payment_mode": "UPI",
        "auto_renew": "Yes"
    }
])


# --------------------------------------------------
# VALIDATE INPUT FEATURES
# --------------------------------------------------

feature_columns = numeric_features + categorical_features

assert set(new_subscriber.columns) == set(feature_columns)

new_subscriber = new_subscriber[feature_columns]


# --------------------------------------------------
# TRANSFORM USING EXISTING PREPROCESSOR
# --------------------------------------------------

processed_subscriber = preprocessor.transform(
    new_subscriber
)


# --------------------------------------------------
# PREDICT EXISTING CLUSTER
# --------------------------------------------------

predicted_cluster = int(
    kmeans.predict(processed_subscriber)[0]
)

print("\nNEW SUBSCRIBER DETAILS")
print(new_subscriber.to_string(index=False))

print("\nCLUSTER ASSIGNMENT")
print("Assigned cluster:", predicted_cluster)

if predicted_cluster == 0:
    print("Segment: Established, higher-spend subscribers")
elif predicted_cluster == 1:
    print("Segment: Lower-spend, higher-risk subscribers")

print("\nNEW SUBSCRIBER ASSIGNMENT COMPLETED.")
