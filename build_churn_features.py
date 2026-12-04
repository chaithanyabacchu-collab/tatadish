
import pandas as pd
from pathlib import Path

# Load Part A cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Convert recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Define six-month observation window
cutoff = pd.Timestamp("2026-03-31")
start = pd.Timestamp("2025-10-01")

recharges = recharges[
    recharges["recharge_date"].between(start, cutoff)
].copy()

# Count successful and failed recharges
recharges["success_flag"] = (
    recharges["status"] == "success"
).astype(int)

recharges["failed_flag"] = (
    recharges["status"] == "failed"
).astype(int)

features = recharges.groupby("subscriber_id").agg(
    n_success_6m=("success_flag", "sum"),
    n_failed_6m=("failed_flag", "sum")
)

# Find the last successful recharge
last_success = (
    recharges[recharges["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .rename("last_success_date")
)

features = features.join(last_success)

# Join features to all subscribers
data = subscribers.merge(
    features,
    on="subscriber_id",
    how="left"
)

# Subscribers without recharge records get zero counts
data["n_success_6m"] = data["n_success_6m"].fillna(0).astype(int)
data["n_failed_6m"] = data["n_failed_6m"].fillna(0).astype(int)

# Calculate recency
data["recency_days"] = (
    cutoff - data["last_success_date"]
).dt.days

data.drop(columns=["last_success_date"], inplace=True)

# Save the feature dataset
Path("outputs").mkdir(exist_ok=True)

data.to_csv("outputs/churn_features.csv", index=False)

print("Feature engineering completed!")
print("Dataset shape:", data.shape)
print("\nNew features:")
print(data[[
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]].head())

print("\nMissing values:")
print(data[[
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]].isnull().sum())

print("\nSaved: outputs/churn_features.csv")

