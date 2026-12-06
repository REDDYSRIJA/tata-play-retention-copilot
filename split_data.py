
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/clean/model_features.csv")
TRAIN_FILE = Path("data/clean/train.csv")
TEST_FILE = Path("data/clean/test.csv")

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# LOAD FEATURE DATASET
# --------------------------------------------------

data = pd.read_csv(INPUT_FILE)

print("FEATURE DATASET:", data.shape)


# --------------------------------------------------
# SEPARATE FEATURES AND TARGET
# --------------------------------------------------

target = "churned"
identifier = "subscriber_id"

X = data.drop(columns=[target, identifier])
y = data[target]

print("\nFEATURE COUNT:", X.shape[1])
print("TARGET COUNT:", len(y))


# --------------------------------------------------
# STRATIFIED TRAIN/TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Keep subscriber IDs for traceability.
train_ids = data.loc[X_train.index, identifier]
test_ids = data.loc[X_test.index, identifier]

train_data = X_train.copy()
train_data.insert(0, identifier, train_ids)
train_data[target] = y_train

test_data = X_test.copy()
test_data.insert(0, identifier, test_ids)
test_data[target] = y_test


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

assert len(train_data) == 1920
assert len(test_data) == 480

assert set(train_data[identifier]).isdisjoint(
    set(test_data[identifier])
)

assert train_data[identifier].nunique() == 1920
assert test_data[identifier].nunique() == 480

assert train_data[target].value_counts().to_dict() == {
    0: 1509,
    1: 411
}

assert test_data[target].value_counts().to_dict() == {
    0: 377,
    1: 103
}

print("\nTRAINING SET")
print("Shape:", train_data.shape)
print(train_data[target].value_counts().sort_index())

print("\nTEST SET")
print("Shape:", test_data.shape)
print(test_data[target].value_counts().sort_index())

print("\nSUBSCRIBER OVERLAP")
print(
    "Common IDs:",
    len(set(train_data[identifier]) & set(test_data[identifier]))
)


# --------------------------------------------------
# SAVE SPLIT DATASETS
# --------------------------------------------------

TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)

train_data.to_csv(TRAIN_FILE, index=False)
test_data.to_csv(TEST_FILE, index=False)

print("\nSPLIT FILES SAVED")
print(TRAIN_FILE)
print(TEST_FILE)

print("\nTrain/test split validation passed.")
