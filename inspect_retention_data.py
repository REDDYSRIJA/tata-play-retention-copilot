
import pandas as pd
from pathlib import Path

files = [
    "data/clean/subscribers.csv",
    "data/clean/model_features.csv",
    "data/clean/recharges.csv",
    "outputs/revenue_at_risk.csv"
]

for file in files:

    path = Path(file)

    print("\n" + "=" * 60)
    print(file)
    print("=" * 60)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
