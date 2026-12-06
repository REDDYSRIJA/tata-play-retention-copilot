
import sqlite3
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DB_FILE = Path("data/tataplay.db")
SQL_FILE = Path("sql/queries.sql")


# --------------------------------------------------
# CONNECT TO DATABASE
# --------------------------------------------------

connection = sqlite3.connect(DB_FILE)


# --------------------------------------------------
# READ SQL QUERIES
# --------------------------------------------------

sql_text = SQL_FILE.read_text(encoding="utf-8")

queries = []
current_query = ""

for line in sql_text.splitlines():
    current_query += line + "\n"

    if sqlite3.complete_statement(current_query):
        if current_query.strip():
            queries.append(current_query.strip())
        current_query = ""

if current_query.strip():
    raise ValueError("An incomplete SQL statement was found.")


# --------------------------------------------------
# EXECUTE QUERIES
# --------------------------------------------------

print("TATA PLAY DATABASE - SQL ANALYSIS")
print("=" * 60)

for index, query in enumerate(queries, start=1):

    if not query.rstrip().endswith(";"):
        continue

    print(f"\nQUERY {index}")
    print("-" * 60)

    result = pd.read_sql_query(query, connection)

    headers = " | ".join(str(column) for column in result.columns)

    print(headers)
    print("-" * len(headers))

    # IMPORTANT: This loop must be inside the main query loop
    for row in result.itertuples(index=False, name=None):
        print(" | ".join(str(value) for value in row))


# --------------------------------------------------
# CLOSE CONNECTION
# --------------------------------------------------

connection.close()

print("\nAll SQL queries executed successfully.")
