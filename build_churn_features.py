
import pandas as pd
from pathlib import Path

from features import add_recharge_features

# Load Part A cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Define the same six-month observation window
cutoff = pd.Timestamp("2026-03-31")
start = pd.Timestamp("2025-10-01")

# Build shared features
features = add_recharge_features(
    subscribers,
    recharges,
    start,
    cutoff,
)

# Save the feature dataset
Path("outputs").mkdir(exist_ok=True)
features.to_csv("outputs/churn_features.csv", index=False)

print("Feature engineering completed!")
print("Dataset shape:", features.shape)

print("\nNew features:")
print(features[
    ["n_success_6m", "n_failed_6m", "recency_days"]
].head())

print("\nMissing values:")
print(features[
    ["n_success_6m", "n_failed_6m", "recency_days"]
].isnull().sum())

print("\nSaved: outputs/churn_features.csv")
