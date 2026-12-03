
import pandas as pd

raw = pd.read_csv(
    "data/raw/recharges.csv",
    dtype="string",
    keep_default_na=False
)

amount = raw["amount_inr"].str.strip()

# Convert empty strings to missing values
amount = amount.replace("", pd.NA)

# Convert valid numbers
numeric_amount = pd.to_numeric(
    amount,
    errors="coerce"
)

print("Total recharge rows:", len(raw))
print("Blank amounts:", amount.isna().sum())
print("Invalid amounts:", (amount.notna() & numeric_amount.isna()).sum())

print("\nExamples of invalid amount values:")
print(amount[amount.notna() & numeric_amount.isna()].head(15).to_list())
