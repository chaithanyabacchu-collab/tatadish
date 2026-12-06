
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


# =====================================================
# TASK 4: REVENUE AT RISK
# =====================================================

print("\n========== TASK 4: REVENUE AT RISK ==========\n")


# 1. LOAD DATASETS
subscribers = pd.read_csv("data/clean/subscribers.csv")
features_data = pd.read_csv("outputs/churn_features.csv")
test_data = pd.read_csv("outputs/test_data.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")


# 2. DEFINE THE SEVEN REGRESSION FEATURES

feats = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"


# 3. RECOVER ORIGINAL TEST SUBSCRIBER IDS

# Recreate the exact Part B test split.

if "subscriber_id" not in features_data.columns:
    raise ValueError(
        "subscriber_id missing from churn_features.csv. "
        "Cannot safely recover original test IDs."
    )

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

X = features_data[feature_columns].copy()
y = features_data["churned"].astype(int)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Recover original IDs using the preserved row indexes.
original_test_ids = (
    features_data.loc[X_test.index, "subscriber_id"]
    .reset_index(drop=True)
)

# Verify test data alignment.
if len(test_data) != len(X_test):
    raise ValueError("Test data row count mismatch!")

if len(test_scores) != len(X_test):
    raise ValueError("Test scores row count mismatch!")

pd.testing.assert_frame_equal(
    X_test.reset_index(drop=True),
    test_data[feature_columns].reset_index(drop=True),
    check_dtype=False
)

if not np.array_equal(
    y_test.reset_index(drop=True).to_numpy(),
    test_scores["churned"].to_numpy()
):
    raise ValueError("Test labels do not match!")

print("Original subscriber IDs recovered successfully!")
print("Test subscribers:", len(original_test_ids))


# 4. TRAIN THE BEST RIDGE MODEL
# Same procedure as Task 3.

d = subscribers[subscribers["churned"] == 0].copy()

X_train, X_validation, y_train, y_validation = train_test_split(
    d[feats],
    d[target],
    test_size=0.20,
    random_state=42
)

alphas = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

ridge_pipeline = Pipeline([
    ("sc", StandardScaler()),
    ("m", Ridge())
])

grid = GridSearchCV(
    ridge_pipeline,
    {"m__alpha": alphas},
    cv=5,
    scoring="r2"
)

grid.fit(X_train, y_train)

best_ridge = grid.best_estimator_

print("\nBest Ridge alpha:", grid.best_params_["m__alpha"])
print("Best Ridge CV R2:", round(grid.best_score_, 4))


# 5. PREDICT NEXT-CYCLE RECHARGE FOR ALL 480

predicted_recharge = best_ridge.predict(
    test_data[feats]
)

# No negative recharge values should be reported.
predicted_recharge = np.maximum(predicted_recharge, 0)


# 6. PREPARE THE FINAL DATAFRAME

result = pd.DataFrame({
    "subscriber_id": original_test_ids,
    "churn_probability": test_scores["churn_probability"],
    "predicted_next_recharge_inr": predicted_recharge,
    "churned": test_scores["churned"].astype(int)
})


# 7. CALCULATE REVENUE AT RISK

result["revenue_at_risk_inr"] = (
    result["churn_probability"]
    * result["predicted_next_recharge_inr"]
)


# 8. ADD SEGMENT NAMES

result = result.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

if result["segment_name"].isna().any():
    raise ValueError("Some subscriber segment names are missing!")


# 9. SELECT TOP 15 SUBSCRIBERS

priority = result.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15).copy()

priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]


# 10. SAVE OUTPUT CSV

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "retention_priority.csv"

priority.to_csv(output_file, index=False)


# 11. REPORT RESULTS

total_revenue_risk = priority["revenue_at_risk_inr"].sum()

actual_churners = int(priority["churned"].sum())

print("\n========== TOP 15 RETENTION PRIORITY ==========\n")

print(priority.to_string(index=False))

print("\n========== TASK 4 RESULTS ==========")

print(
    "Total revenue at risk among top 15: INR",
    round(total_revenue_risk, 2)
)

print(
    "Actual churners among top 15:",
    actual_churners,
    "/ 15"
)

print("\nFile saved successfully:")
print(output_file)

print("\n========== TASK 4 COMPLETED ==========\n")
