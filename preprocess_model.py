
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. Load datasets
train = pd.read_csv("outputs/train_data.csv")
validation = pd.read_csv("outputs/validation_data.csv")
test = pd.read_csv("outputs/test_data.csv")

# 2. Separate features and target
X_train = train.drop(columns=["churned"])
y_train = train["churned"]

X_val = validation.drop(columns=["churned"])
y_val = validation["churned"]

X_test = test.drop(columns=["churned"])
y_test = test["churned"]

# 3. Define numerical columns
numeric_features = [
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

# 4. Define categorical columns
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# 5. Numerical preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Combine using ColumnTransformer
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 8. Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# 9. Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# 10. Verify results
print("\n--- PREPROCESSING RESULTS ---")

print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("Number of output columns:",
      len(preprocessor.get_feature_names_out()))

# 11. Check learned median age
age_index = numeric_features.index("age")

median_age = preprocessor.named_transformers_[
    "num"
].named_steps["imputer"].statistics_[age_index]

print("Learned median age:", median_age)

# 12. Check scaler mean of tenure
tenure_index = numeric_features.index("tenure_months")

tenure_mean = preprocessor.named_transformers_[
    "num"
].named_steps["scaler"].mean_[tenure_index]

print("Learned tenure mean:", tenure_mean)

# 13. Check missing values
for name, data in [
    ("Training", X_train_processed),
    ("Validation", X_val_processed),
    ("Testing", X_test_processed)
]:
    if hasattr(data, "toarray"):
        data = data.toarray()

    print(name, "missing values:", np.isnan(data).sum())

print("\nPreprocessing completed successfully!")

