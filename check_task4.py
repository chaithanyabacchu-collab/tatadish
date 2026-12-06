
import pandas as pd

files = [
    "data/clean/subscribers.csv",
    "outputs/test_scores.csv",
    "outputs/test_data.csv",
    "outputs/segments.csv"
]

for file in files:
    print("\n" + "=" * 60)
    print("FILE:", file)

    df = pd.read_csv(file)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())
