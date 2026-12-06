
import sqlite3
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

DB_FILE = Path("data/tataplay.db")

SUBSCRIBERS_FILE = Path("data/clean/subscribers.csv")
RECHARGES_FILE = Path("data/clean/recharges.csv")
PLANS_FILE = Path("data/raw/plans.csv")


# --------------------------------------------------
# 2. LOAD CSV FILES
# --------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)
plans = pd.read_csv(PLANS_FILE)

print("SOURCE DATA COUNTS")
print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
print("Plans:", len(plans))


# --------------------------------------------------
# 3. CREATE DATABASE DIRECTORY
# --------------------------------------------------

DB_FILE.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 4. CONNECT TO SQLITE DATABASE
# --------------------------------------------------

# Recreate the database each time this script runs.
if DB_FILE.exists():
    DB_FILE.unlink()

connection = sqlite3.connect(DB_FILE)
cursor = connection.cursor()

# Enable foreign key enforcement in SQLite.
cursor.execute("PRAGMA foreign_keys = ON;")


# --------------------------------------------------
# 5. CREATE TABLES
# --------------------------------------------------

cursor.executescript("""
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    hd_included INTEGER NOT NULL,
    channel_count INTEGER NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    city TEXT,
    plan_id TEXT,
    tenure_months INTEGER,
    age REAL,
    payment_mode TEXT,
    auto_renew TEXT,
    add_on_count INTEGER,
    monthly_recharge_inr INTEGER,
    hours_watched_per_week REAL,
    hd_hours_per_week REAL,
    sports_hours_per_week REAL,
    channels_watched INTEGER,
    support_calls_90d INTEGER,
    closure_request_logged TEXT,
    next_cycle_recharge_inr REAL,
    churned INTEGER,
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
);

CREATE TABLE recharges (
    recharge_id TEXT PRIMARY KEY,
    subscriber_id TEXT NOT NULL,
    recharge_date TEXT,
    amount_inr INTEGER,
    status TEXT,
    channel TEXT,
    FOREIGN KEY (subscriber_id)
        REFERENCES subscribers(subscriber_id)
);
""")


# --------------------------------------------------
# 6. INSERT DATA INTO TABLES
# --------------------------------------------------

plans.to_sql(
    "plans",
    connection,
    if_exists="append",
    index=False
)

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="append",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="append",
    index=False
)

connection.commit()


# --------------------------------------------------
# 7. VALIDATE ROW COUNTS
# --------------------------------------------------

print("\nDATABASE TABLE COUNTS")

expected_counts = {
    "plans": len(plans),
    "subscribers": len(subscribers),
    "recharges": len(recharges)
}

for table, expected in expected_counts.items():
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    actual = cursor.fetchone()[0]

    print(f"{table}: {actual}")

    assert actual == expected, (
        f"Row count mismatch in {table}: "
        f"expected {expected}, got {actual}"
    )


# --------------------------------------------------
# 8. VALIDATE PRIMARY KEYS
# --------------------------------------------------

for table, column in [
    ("plans", "plan_id"),
    ("subscribers", "subscriber_id"),
    ("recharges", "recharge_id")
]:
    cursor.execute(
        f"SELECT COUNT(*) FROM {table} "
        f"WHERE {column} IS NULL"
    )
    null_count = cursor.fetchone()[0]

    cursor.execute(
        f"SELECT COUNT(*) FROM ("
        f"SELECT {column} FROM {table} "
        f"GROUP BY {column} HAVING COUNT(*) > 1)"
    )
    duplicate_count = cursor.fetchone()[0]

    assert null_count == 0, f"NULL primary keys in {table}"
    assert duplicate_count == 0, f"Duplicate primary keys in {table}"

print("\nPrimary key validation passed.")


# --------------------------------------------------
# 9. VALIDATE FOREIGN KEYS
# --------------------------------------------------

cursor.execute("PRAGMA foreign_key_check;")
foreign_key_errors = cursor.fetchall()

assert len(foreign_key_errors) == 0, (
    f"Foreign key errors found: {foreign_key_errors}"
)

print("Foreign key validation passed.")


# --------------------------------------------------
# 10. DISPLAY TABLE SCHEMAS
# --------------------------------------------------

print("\nDATABASE SCHEMAS")

for table in ["plans", "subscribers", "recharges"]:
    cursor.execute(f"PRAGMA table_info({table})")

    print(f"\n{table.upper()}")

    for column in cursor.fetchall():
        print(f"{column[1]} - {column[2]}")


# --------------------------------------------------
# 11. CLOSE CONNECTION
# --------------------------------------------------

connection.close()

print("\nDATABASE CREATED SUCCESSFULLY")
print("Database location:", DB_FILE)
