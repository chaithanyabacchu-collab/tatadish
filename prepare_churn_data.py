
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Load the feature-engineered dataset
data = pd.read_csv("outputs/churn_features.csv")

print("Dataset loaded successfully")
print("Dataset shape:", data.shape)

# 2. Define target column
TARGET = "churned"

y = data[TARGET].astype(int)

# 3. Select the 16 permitted model features
numerical_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_columns = numerical_features + categorical_features

# 4. Verify that all required columns exist
missing_columns = [
    col for col in feature_columns + [TARGET]
    if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

X = data[feature_columns].copy()

print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))
print("Total model features:", X.shape[1])

# 5. First split: 80% development, 20% test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# 6. Second split: 75% training, 25% validation
# This produces 60% train, 20% validation, 20% test overall.
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

# 7. Display split information
print("\n--- SPLIT RESULTS ---")

for name, X_part, y_part in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Testing", X_test, y_test)
]:
    print(f"\n{name} dataset")
    print("Rows:", len(X_part))
    print("Features:", X_part.shape[1])
    print("Churn counts:")
    print(y_part.value_counts().sort_index())

# 8. Save the split datasets
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

for name, X_part, y_part in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test)
]:
    split_data = X_part.copy()
    split_data[TARGET] = y_part.values
    split_data.to_csv(
        output_dir / f"{name}_data.csv",
        index=False
    )

print("\nAll split datasets saved successfully!")
print("Files saved inside outputs/")
