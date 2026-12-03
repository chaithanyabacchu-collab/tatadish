import pandas as pd

df = pd.read_csv("data/raw/tickets.csv")
print(df.columns.tolist())
print("Ticket dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nCategory counts:")
print(df["true_category"].value_counts(dropna=False))