
import pandas as pd
import os

# Load raw recharge data
recharges = pd.read_csv("data/raw/recharges.csv")

# Load cleaned subscribers
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Original recharge rows:", len(recharges))

# 1. Remove exact duplicate rows
recharges = recharges.drop_duplicates()

# 2. Keep only existing subscribers
valid_ids = subscribers["subscriber_id"].astype(str)
recharges["subscriber_id"] = recharges["subscriber_id"].astype(str)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# 3. Convert status to lowercase
recharges["status"] = recharges["status"].astype("string").str.strip().str.lower()

# 4. Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# 5. Rebuild missing/invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers[
    ["subscriber_id", "monthly_recharge_inr"]
].copy()

monthly_amounts["subscriber_id"] = monthly_amounts["subscriber_id"].astype(str)

recharges = recharges.merge(
    monthly_amounts,
    on="subscriber_id",
    how="left"
)

missing_before = recharges["amount_inr"].isna().sum()

recharges["amount_inr"] = recharges["amount_inr"].fillna(
    recharges["monthly_recharge_inr"]
)

# Remove helper column
recharges = recharges.drop(columns=["monthly_recharge_inr"])

# 6. Parse recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Save cleaned data
os.makedirs("data/clean", exist_ok=True)

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

print("\nRecharge cleaning completed!")
print("Final rows:", len(recharges))
print("Missing amounts rebuilt:", missing_before)
print("Remaining missing amounts:", recharges["amount_inr"].isna().sum())
print("Saved: data/clean/recharges.csv")
