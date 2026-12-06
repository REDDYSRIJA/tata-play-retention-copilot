
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

RAW_FILE = Path("data/raw/recharges.csv")
CLEAN_FILE = Path("data/clean/recharges.csv")
SUBSCRIBER_FILE = Path("data/clean/subscribers.csv")


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

recharges = pd.read_csv(RAW_FILE)
subscribers = pd.read_csv(SUBSCRIBER_FILE)

print("RAW RECHARGE DATA")
print("Rows before cleaning:", len(recharges))


# --------------------------------------------------
# 3. REMOVE EXACT DUPLICATES
# --------------------------------------------------

before = len(recharges)

recharges = recharges.drop_duplicates().copy()

duplicates_removed = before - len(recharges)

print("\nDUPLICATE REMOVAL")
print("Duplicates removed:", duplicates_removed)
print("Rows remaining:", len(recharges))


# --------------------------------------------------
# 4. CLEAN RECHARGE AMOUNTS
# --------------------------------------------------

recharges["amount_inr"] = (
    recharges["amount_inr"]
    .astype(str)
    .str.strip()
    .str.replace(r"(?i)^INR\s*", "", regex=True)
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print("\nAMOUNT CLEANING")
print("Missing or invalid amounts:", recharges["amount_inr"].isna().sum())


# --------------------------------------------------
# 5. STANDARDIZE STATUS
# --------------------------------------------------

recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

print("\nSTANDARDIZED STATUS")
print(recharges["status"].value_counts().to_string())


# --------------------------------------------------
# 6. STANDARDIZE CHANNEL
# --------------------------------------------------

recharges["channel"] = (
    recharges["channel"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# --------------------------------------------------
# 7. CLEAN RECHARGE DATES
# --------------------------------------------------

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

print("\nDATE CLEANING")
print("Invalid dates:", recharges["recharge_date"].isna().sum())


# --------------------------------------------------
# 8. REMOVE ORPHAN SUBSCRIBER REFERENCES
# --------------------------------------------------

valid_subscriber_ids = set(subscribers["subscriber_id"])

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

orphans_removed = before - len(recharges)

print("\nORPHAN REFERENCE REMOVAL")
print("Orphan records removed:", orphans_removed)
print("Rows remaining:", len(recharges))


# --------------------------------------------------
# 9. VALIDATE CLEANED DATA
# --------------------------------------------------

assert recharges["recharge_id"].is_unique
assert recharges["subscriber_id"].isin(valid_subscriber_ids).all()
assert recharges["amount_inr"].notna().all()
assert recharges["recharge_date"].notna().all()

assert set(recharges["status"].unique()).issubset(
    {"success", "failed", "pending"}
)

assert set(recharges["channel"].unique()).issubset(
    {"app", "retail", "web"}
)


# --------------------------------------------------
# 10. SAVE CLEANED DATA
# --------------------------------------------------

CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)

recharges.to_csv(CLEAN_FILE, index=False)

print("\nFINAL RECHARGE SUMMARY")
print("Total cleaned recharge records:", len(recharges))
print("Unique recharge IDs:", recharges["recharge_id"].nunique())

print("\nStatus distribution:")
print(recharges["status"].value_counts().to_string())

print("\nChannel distribution:")
print(recharges["channel"].value_counts().to_string())

print("\nOutput file:", CLEAN_FILE)

print("\nAll recharge cleaning validations passed.")
