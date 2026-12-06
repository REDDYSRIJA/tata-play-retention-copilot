
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

RAW_FILE = Path("data/raw/subscribers.csv")
OUTPUT_DIR = Path("data/clean")
OUTPUT_FILE = OUTPUT_DIR / "subscribers.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. LOAD RAW DATA
# --------------------------------------------------

df = pd.read_csv(RAW_FILE)

print("RAW SUBSCRIBER DATA")
print("Rows before cleaning:", len(df))

# --------------------------------------------------
# 2. REMOVE EXACT DUPLICATES
# --------------------------------------------------

duplicates_removed = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("\nDUPLICATE REMOVAL")
print("Duplicates removed:", duplicates_removed)
print("Rows after removal:", len(df))

# --------------------------------------------------
# 3. STANDARDIZE CITY NAMES
# --------------------------------------------------

city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",

    "delhi": "Delhi",
    "new delhi": "Delhi",

    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",

    "chennai": "Chennai",
    "madras": "Chennai",

    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",

    "pune": "Pune",

    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

df["city"] = (
    df["city"]
    .str.strip()
    .str.casefold()
    .map(city_mapping)
)

if df["city"].isna().any():
    raise ValueError("Unexpected city spelling found.")

print("\nCITY STANDARDIZATION")
print(df["city"].value_counts().to_string())

# --------------------------------------------------
# 4. STANDARDIZE AUTO RENEW
# --------------------------------------------------

auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["auto_renew"] = (
    df["auto_renew"]
    .str.strip()
    .str.casefold()
    .map(auto_renew_mapping)
)

if df["auto_renew"].isna().any():
    raise ValueError("Unexpected auto_renew value found.")

print("\nAUTO RENEW STANDARDIZATION")
print(df["auto_renew"].value_counts().to_string())

# --------------------------------------------------
# 5. CLEAN INVALID AGE VALUES
# --------------------------------------------------

df["age"] = pd.to_numeric(df["age"], errors="coerce")

invalid_age_mask = ~df["age"].between(10, 100)

invalid_age_count = (
    invalid_age_mask & df["age"].notna()
).sum()

df.loc[invalid_age_mask, "age"] = pd.NA

print("\nAGE CLEANING")
print("Invalid ages converted to missing:", invalid_age_count)
print("Missing ages after cleaning:", df["age"].isna().sum())

# --------------------------------------------------
# 6. FINAL VALIDATION
# --------------------------------------------------

assert len(df) == 2400
assert df["city"].nunique() == 7
assert set(df["auto_renew"].unique()) == {"Yes", "No"}
assert df["age"].dropna().between(10, 100).all()
assert df["subscriber_id"].nunique() == 2400

# --------------------------------------------------
# 7. SAVE CLEAN DATA
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nFINAL SUBSCRIBER SUMMARY")
print("Total cleaned subscribers:", len(df))
print("Missing age:", df["age"].isna().sum())
print("Missing payment mode:", df["payment_mode"].isna().sum())
print("Churned subscribers:", df["churned"].sum())
print("Output file:", OUTPUT_FILE)

print("\nSUBSCRIBER CLEANING COMPLETED SUCCESSFULLY")
