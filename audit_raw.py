
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")

subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")

print("=" * 65)
print("TATA PLAY - RAW DATA QUALITY AUDIT")
print("=" * 65)


def audit_dataframe(name, df):
    print(f"\n{'=' * 65}")
    print(f"DATASET: {name}")
    print("=" * 65)

    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\nMISSING VALUE AUDIT")
    print("-" * 65)

    missing = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })

    print(missing.to_string())

    print("\nCOLUMN DATA TYPES")
    print(df.dtypes.to_string())


# Audit subscribers
audit_dataframe("SUBSCRIBERS", subscribers)

print("\nSUBSCRIBER-SPECIFIC CHECKS")
print("-" * 65)

print("Distinct subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Distinct raw city spellings:",
      subscribers["city"].nunique())

print("Distinct raw auto_renew spellings:",
      subscribers["auto_renew"].nunique())

age = pd.to_numeric(subscribers["age"], errors="coerce")

invalid_age = age.notna() & ~age.between(10, 100)

print("Non-missing ages outside 10-100:",
      invalid_age.sum())

print("Blank age values:",
      subscribers["age"].isna().sum())

print("Blank payment_mode values:",
      subscribers["payment_mode"].isna().sum())

print("Blank next_cycle_recharge_inr values:",
      subscribers["next_cycle_recharge_inr"].isna().sum())


# Audit recharges
audit_dataframe("RECHARGES", recharges)

print("\nRECHARGE-SPECIFIC CHECKS")
print("-" * 65)

print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())

print("Distinct raw status spellings:",
      recharges["status"].nunique())

amount = recharges["amount_inr"].astype("string").str.strip()

plain_number = amount.str.fullmatch(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",
    na=False
)

print("Amount values that are not plain numbers:",
      (~plain_number).sum())

subscriber_ids = set(subscribers["subscriber_id"].dropna())

unknown_subscribers = (
    ~recharges["subscriber_id"].isin(subscriber_ids)
)

print("Recharge rows with unknown subscriber IDs:",
      unknown_subscribers.sum())

print("\n" + "=" * 65)
print("RAW DATA AUDIT COMPLETED")
print("=" * 65)
