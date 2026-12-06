
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

TRAIN_FILE = Path("data/clean/train.csv")
TEST_FILE = Path("data/clean/test.csv")

MODEL_FILE = Path("outputs/churn_model.joblib")
CV_FILE = Path("outputs/cv_model_comparison.csv")
SCORES_FILE = Path("outputs/test_scores.csv")

TARGET = "churned"
IDENTIFIER = "subscriber_id"

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

X_train = train_data.drop(columns=[TARGET, IDENTIFIER])
y_train = train_data[TARGET]

X_test = test_data.drop(columns=[TARGET, IDENTIFIER])
y_test = test_data[TARGET]

print("TRAINING DATA:", X_train.shape)
print("TEST DATA:", X_test.shape)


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

assert len(numeric_features) == 12
assert len(categorical_features) == 4
assert set(X_train.columns) == set(
    numeric_features + categorical_features
)


# --------------------------------------------------
# NUMERIC PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# --------------------------------------------------
# CATEGORICAL PREPROCESSING
# --------------------------------------------------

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


# --------------------------------------------------
# COMBINE PREPROCESSING
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# --------------------------------------------------
# DEFINE CLASSIFICATION MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}


# --------------------------------------------------
# CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "roc_auc": "roc_auc",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

comparison_results = []
pipelines = {}

print("\nCROSS-VALIDATION RESULTS")
print("=" * 65)

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipelines[name] = pipeline

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    result = {
        "model": name,
        "mean_roc_auc": scores["test_roc_auc"].mean(),
        "std_roc_auc": scores["test_roc_auc"].std(),
        "mean_precision": scores["test_precision"].mean(),
        "mean_recall": scores["test_recall"].mean(),
        "mean_f1": scores["test_f1"].mean()
    }

    comparison_results.append(result)

    print(f"\n{name}")
    print(f"ROC-AUC:  {result['mean_roc_auc']:.4f}")
    print(f"Precision: {result['mean_precision']:.4f}")
    print(f"Recall:    {result['mean_recall']:.4f}")
    print(f"F1-score:  {result['mean_f1']:.4f}")


# --------------------------------------------------
# SELECT BEST MODEL USING MEAN ROC-AUC
# --------------------------------------------------

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="mean_roc_auc",
    ascending=False
).reset_index(drop=True)

best_model_name = comparison_df.iloc[0]["model"]
best_pipeline = pipelines[best_model_name]

print("\nMODEL COMPARISON SUMMARY")
print(comparison_df.to_string(index=False))

print("\nSELECTED MODEL:", best_model_name)


# --------------------------------------------------
# THRESHOLD OPTIMIZATION USING TRAINING OOF PREDICTIONS
# --------------------------------------------------

oof_probabilities = cross_val_predict(
    best_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.01)

threshold_results = []

for threshold in thresholds:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    score = fbeta_score(
        y_train,
        predictions,
        beta=2,
        zero_division=0
    )

    threshold_results.append(
        (threshold, score)
    )

best_threshold, best_f2 = max(
    threshold_results,
    key=lambda item: item[1]
)

print("\nTHRESHOLD OPTIMIZATION")
print("Selected threshold:", round(best_threshold, 2))
print("Training OOF F2-score:", round(best_f2, 4))


# --------------------------------------------------
# FINAL MODEL FIT
# --------------------------------------------------

best_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# TEST SET EVALUATION
# --------------------------------------------------

test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_metrics = {
    "model": best_model_name,
    "threshold": best_threshold,
    "accuracy": accuracy_score(y_test, test_predictions),
    "precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "f1": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "f2": fbeta_score(
        y_test, test_predictions, beta=2, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_probabilities)
}

print("\nFINAL TEST SET RESULTS")
print("=" * 65)

for metric, value in test_metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_predictions))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    )
)


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

Path("outputs").mkdir(parents=True, exist_ok=True)

comparison_df.to_csv(CV_FILE, index=False)

pd.DataFrame([test_metrics]).to_csv(
    SCORES_FILE,
    index=False
)

joblib.dump(
    {
        "model": best_pipeline,
        "threshold": float(best_threshold),
        "model_name": best_model_name,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target": TARGET
    },
    MODEL_FILE
)

print("\nSAVED OUTPUTS")
print(CV_FILE)
print(SCORES_FILE)
print(MODEL_FILE)

print("\nMODEL TRAINING AND EVALUATION COMPLETED.")
