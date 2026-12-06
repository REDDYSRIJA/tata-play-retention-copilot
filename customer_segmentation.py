import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/clean/model_features.csv")
SEGMENTS_FILE = Path("outputs/segments.csv")
METRICS_FILE = Path("outputs/kmeans_evaluation.csv")
PLOT_FILE = Path("outputs/kmeans_silhouette.png")

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

data = pd.read_csv(INPUT_FILE)

subscriber_ids = data["subscriber_id"]

# Churn is excluded from clustering to avoid
# defining segments using the outcome being studied.
X = data.drop(
    columns=[
        "subscriber_id",
        "churned"
    ]
)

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


# --------------------------------------------------
# PREPROCESSING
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

X_processed = preprocessor.fit_transform(X)

print("ORIGINAL DATA SHAPE:", X.shape)
print("PROCESSED DATA SHAPE:", X_processed.shape)


# --------------------------------------------------
# EVALUATE K-MEANS FOR K = 2 TO 8
# --------------------------------------------------

evaluation_results = []
trained_models = {}

print("\nK-MEANS EVALUATION")
print("=" * 60)

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    labels = model.fit_predict(X_processed)

    score = silhouette_score(
        X_processed,
        labels
    )

    evaluation_results.append({
        "k": k,
        "inertia": model.inertia_,
        "silhouette_score": score
    })

    trained_models[k] = model

    print(
        f"K={k} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Silhouette={score:.4f}"
    )


# --------------------------------------------------
# SELECT K USING SILHOUETTE SCORE
# --------------------------------------------------

evaluation_df = pd.DataFrame(evaluation_results)

best_k = int(
    evaluation_df.loc[
        evaluation_df["silhouette_score"].idxmax(),
        "k"
    ]
)

best_model = trained_models[best_k]

print("\nSELECTED NUMBER OF CLUSTERS:", best_k)


# --------------------------------------------------
# ASSIGN CLUSTERS
# --------------------------------------------------

data["cluster"] = best_model.labels_


# --------------------------------------------------
# CLUSTER PROFILING
# --------------------------------------------------

print("\nCLUSTER SIZES")
print(data["cluster"].value_counts().sort_index())

profile_columns = [
    "tenure_months",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "support_calls_90d",
    "recharge_count_6m",
    "failed_recharges_6m",
    "avg_successful_recharge_amount_6m",
    "churned"
]

cluster_profile = data.groupby("cluster")[
    profile_columns
].mean().round(2)

print("\nCLUSTER PROFILE")
print(cluster_profile.to_string())

print("\nMOST COMMON PLAN BY CLUSTER")
print(
    data.groupby("cluster")["plan_id"]
    .agg(lambda values: values.mode().iloc[0])
)

print("\nMOST COMMON CITY BY CLUSTER")
print(
    data.groupby("cluster")["city"]
    .agg(lambda values: values.mode().iloc[0])
)


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

Path("outputs").mkdir(exist_ok=True)

CLUSTER_MODEL_FILE = Path("outputs/kmeans_model.joblib")

data[["subscriber_id", "cluster", "churned"]].to_csv(
    SEGMENTS_FILE,
    index=False
)

evaluation_df.to_csv(
    METRICS_FILE,
    index=False
)

plt.figure(figsize=(8, 5))

plt.plot(
    evaluation_df["k"],
    evaluation_df["silhouette_score"],
    marker="o"
)

plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette score")
plt.title("K-Means Cluster Evaluation")
plt.xticks(range(2, 9))
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150)
plt.close()

joblib.dump(
    {
        "preprocessor": preprocessor,
        "kmeans": best_model,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "selected_k": best_k
    },
    CLUSTER_MODEL_FILE
)

print("\nSAVED OUTPUTS")
print(SEGMENTS_FILE)
print(METRICS_FILE)
print(PLOT_FILE)
print(CLUSTER_MODEL_FILE)

print("\nCUSTOMER SEGMENTATION COMPLETED.")