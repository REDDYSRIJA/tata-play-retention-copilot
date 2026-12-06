
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import RidgeCV, LassoCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

TRAIN_FILE = Path("data/clean/train.csv")
TEST_FILE = Path("data/clean/test.csv")

CHURN_MODEL_FILE = Path("outputs/churn_model.joblib")

CORRELATION_FILE = Path("outputs/feature_correlation.csv")
VIF_FILE = Path("outputs/vif_analysis.csv")
SPEND_SCORES_FILE = Path("outputs/spend_model_comparison.csv")
REVENUE_FILE = Path("outputs/revenue_at_risk.csv")
SPEND_MODEL_FILE = Path("outputs/spend_model.joblib")

TARGET = "next_cycle_recharge_inr"
IDENTIFIER = "subscriber_id"
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------


train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

# Load the original cleaned subscriber data to recover
# the regression target, which was intentionally excluded
# from the churn model feature dataset.
subscriber_data = pd.read_csv(
    "data/clean/subscribers.csv"
)

spend_target = subscriber_data[
    ["subscriber_id", "next_cycle_recharge_inr"]
]

# Restore the target using subscriber IDs.
train_data = train_data.merge(
    spend_target,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

test_data = test_data.merge(
    spend_target,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

churn_artifact = joblib.load(CHURN_MODEL_FILE)
churn_model = churn_artifact["model"]
churn_threshold = churn_artifact["threshold"]

print("TRAINING DATA:", train_data.shape)
print("TEST DATA:", test_data.shape)

print(
    "Training known spend targets:",
    train_data["next_cycle_recharge_inr"].notna().sum()
)

print(
    "Testing known spend targets:",
    test_data["next_cycle_recharge_inr"].notna().sum()
)



# --------------------------------------------------
# DEFINE FEATURES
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

feature_columns = numeric_features + categorical_features


# --------------------------------------------------
# SEPARATE REGRESSION TRAINING AND TEST ROWS
# --------------------------------------------------

# The target is missing for churned subscribers.
# Train spend models only where actual spend is known.

regression_train = train_data.dropna(
    subset=[TARGET]
).copy()

regression_test = test_data.dropna(
    subset=[TARGET]
).copy()

X_train = regression_train[feature_columns]
y_train = regression_train[TARGET]

X_test = regression_test[feature_columns]
y_test = regression_test[TARGET]

print("\nSPEND MODEL DATA")
print("Training rows with known spend:", len(regression_train))
print("Testing rows with known spend:", len(regression_test))


# --------------------------------------------------
# MULTICOLLINEARITY: CORRELATION
# --------------------------------------------------

numeric_data = regression_train[numeric_features].copy()

numeric_data = numeric_data.fillna(
    numeric_data.median()
)

correlation = numeric_data.corr()

print("\nNUMERIC FEATURE CORRELATION MATRIX")
print(correlation.round(2).to_string())

correlation.to_csv(CORRELATION_FILE)


# --------------------------------------------------
# MULTICOLLINEARITY: VIF
# --------------------------------------------------

from statsmodels.stats.outliers_influence import variance_inflation_factor

scaled_numeric = StandardScaler().fit_transform(numeric_data)

vif_results = []

for index, feature in enumerate(numeric_features):

    vif_value = variance_inflation_factor(
        scaled_numeric,
        index
    )

    vif_results.append({
        "feature": feature,
        "VIF": vif_value
    })

vif_df = pd.DataFrame(vif_results)

vif_df = vif_df.sort_values(
    "VIF",
    ascending=False
)

print("\nVARIANCE INFLATION FACTOR")
print(vif_df.to_string(index=False))

vif_df.to_csv(VIF_FILE, index=False)


# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# --------------------------------------------------
# DEFINE RIDGE AND LASSO
# --------------------------------------------------

alphas = np.logspace(-3, 3, 30)

models = {
    "Ridge": RidgeCV(
        alphas=alphas,
        cv=5
    ),

    "Lasso": LassoCV(
        alphas=alphas,
        cv=5,
        max_iter=20000,
        random_state=RANDOM_STATE
    )
}


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

results = []
trained_models = {}

print("\nSPEND MODEL COMPARISON")
print("=" * 60)

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "selected_alpha": pipeline.named_steps[
            "regressor"
        ].alpha_
    })

    trained_models[name] = pipeline

    print(f"\n{name}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")
    print(
        "Selected alpha:",
        pipeline.named_steps["regressor"].alpha_
    )


# --------------------------------------------------
# SELECT BEST SPEND MODEL
# --------------------------------------------------

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    "RMSE"
).reset_index(drop=True)

best_model_name = comparison_df.iloc[0]["model"]
best_spend_model = trained_models[best_model_name]

print("\nSELECTED SPEND MODEL:", best_model_name)

comparison_df.to_csv(
    SPEND_SCORES_FILE,
    index=False
)


# --------------------------------------------------
# PREDICT SPEND FOR ALL TEST SUBSCRIBERS
# --------------------------------------------------

# Do not drop churned subscribers here.
# We need predictions for the entire test population.

X_all_test = test_data[feature_columns]

predicted_spend = best_spend_model.predict(
    X_all_test
)

# Recharge amounts cannot be negative.
predicted_spend = np.maximum(
    predicted_spend,
    0
)


# --------------------------------------------------
# PREDICT CHURN PROBABILITIES
# --------------------------------------------------

churn_features = test_data[feature_columns]

churn_probabilities = churn_model.predict_proba(
    churn_features
)[:, 1]

churn_predictions = (
    churn_probabilities >= churn_threshold
).astype(int)


# --------------------------------------------------
# CALCULATE REVENUE AT RISK
# --------------------------------------------------

revenue_data = pd.DataFrame({
    "subscriber_id": test_data[IDENTIFIER],
    "actual_churned": test_data["churned"],
    "predicted_churn": churn_predictions,
    "churn_probability": churn_probabilities,
    "predicted_next_cycle_recharge_inr": predicted_spend
})

# Expected revenue at risk:
# Predicted spend multiplied by churn probability.
revenue_data["expected_revenue_at_risk_inr"] = (
    revenue_data["predicted_next_cycle_recharge_inr"]
    * revenue_data["churn_probability"]
)

# Estimated revenue associated with actual churners
# in the test set, using predicted spend.
revenue_data["actual_churner_revenue_estimate_inr"] = (
    revenue_data["predicted_next_cycle_recharge_inr"]
    * revenue_data["actual_churned"]
)

total_expected_risk = (
    revenue_data["expected_revenue_at_risk_inr"].sum()
)

actual_churner_estimate = (
    revenue_data["actual_churner_revenue_estimate_inr"].sum()
)

print("\nREVENUE AT RISK")
print("=" * 60)

print("Total test subscribers:", len(revenue_data))
print(
    "Actual churned subscribers:",
    int(revenue_data["actual_churned"].sum())
)
print(
    "Subscribers predicted to churn:",
    int(revenue_data["predicted_churn"].sum())
)
print(
    "Expected revenue at risk:",
    round(total_expected_risk, 2)
)
print(
    "Estimated revenue of actual churners:",
    round(actual_churner_estimate, 2)
)


# --------------------------------------------------
# SAVE REVENUE OUTPUT
# --------------------------------------------------

revenue_data.to_csv(
    REVENUE_FILE,
    index=False
)


# --------------------------------------------------
# SAVE SELECTED SPEND MODEL
# --------------------------------------------------

joblib.dump(
    {
        "model": best_spend_model,
        "model_name": best_model_name,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target": TARGET
    },
    SPEND_MODEL_FILE
)


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

assert len(revenue_data) == len(test_data)
assert revenue_data["subscriber_id"].nunique() == len(test_data)
assert revenue_data["predicted_next_cycle_recharge_inr"].notna().all()
assert (revenue_data["predicted_next_cycle_recharge_inr"] >= 0).all()

print("\nSAVED OUTPUTS")
print(CORRELATION_FILE)
print(VIF_FILE)
print(SPEND_SCORES_FILE)
print(REVENUE_FILE)
print(SPEND_MODEL_FILE)

print("\nSPEND PREDICTION AND REVENUE ANALYSIS COMPLETED.")