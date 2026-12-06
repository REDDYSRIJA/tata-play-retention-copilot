
import pandas as pd
from pathlib import Path

raw_dir = Path("data/raw")

print("\nTATA PLAY DATA AUDIT")
print("=" * 50)

for file in sorted(raw_dir.glob("*.csv")):
    df = pd.read_csv(file)

    print(f"\nFile: {file.name}")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Duplicate rows:", df.duplicated().sum())
    print("Missing values:", df.isnull().sum().sum())

    print("Column names:")
    print(list(df.columns))

print("\nPOLICY FILES")
print("=" * 50)

for file in sorted(Path("data/policies").glob("*.txt")):
    print(file.name)

print("\nAUDIT COMPLETED")
