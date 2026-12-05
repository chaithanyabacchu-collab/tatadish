
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. LOAD DATASETS
# ==========================================

train = pd.read_csv("outputs/train_data.csv")
test = pd.read_csv("outputs/test_data.csv")
print("TRAIN COLUMNS:")
print(train.columns.tolist())

print("\nTEST COLUMNS:")
print(test.columns.tolist())

X_train = train.drop(columns=["churned"])
y_train = train["churned"]

X_test = test.drop(columns=["churned"])
y_test = test["churned"]

# Generate row identifiers because the dataset has no subscriber_id
subscriber_ids = [
    f"TEST_{i:04d}" for i in range(1, len(test) + 1)
]

# ==========================================
# 2. DEFINE FEATURES
# ==========================================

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

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


# ==========================================
# 3. CREATE PREPROCESSOR
# ==========================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


# ==========================================
# 4. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

rf_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        max_features=5,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

feature_names = rf_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = rf_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- TOP 5 RANDOM FOREST FEATURES ---")

print(importance_df.head(5).to_string(index=False))


# ==========================================
# 5. TRAIN SELECTED LOGISTIC REGRESSION
# ==========================================

selected_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(
        C=0.1,
        max_iter=1000
    ))
])

selected_model.fit(X_train, y_train)

original_predictions = selected_model.predict(X_test)

original_probabilities = selected_model.predict_proba(
    X_test
)[:, 1]


# ==========================================
# 6. SAVE SELECTED MODEL
# ==========================================

import os

os.makedirs("outputs", exist_ok=True)

model_path = "outputs/churn_model.joblib"

joblib.dump(selected_model, model_path)

print("\nModel saved successfully:", model_path)


# ==========================================
# 7. RELOAD SAVED MODEL
# ==========================================

loaded_model = joblib.load(model_path)

reloaded_predictions = loaded_model.predict(X_test)

reloaded_probabilities = loaded_model.predict_proba(
    X_test
)[:, 1]

print("\n--- MODEL RELOAD VERIFICATION ---")

print(
    "Predictions match:",
    np.array_equal(
        original_predictions,
        reloaded_predictions
    )
)

print(
    "Probabilities match:",
    np.allclose(
        original_probabilities,
        reloaded_probabilities
    )
)


# ==========================================
# 8. CREATE TEST SCORES CSV
# ==========================================

test_scores = pd.DataFrame({
    "subscriber_id": subscriber_ids,
    "churn_probability": reloaded_probabilities,
    "churned": y_test
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\n--- TEST SCORES CREATED ---")

print(test_scores.head())

print("\nTotal test subscribers:", len(test_scores))

print(
    "CSV columns:",
    test_scores.columns.tolist()
)


# ==========================================
# 9. FINAL VERIFICATION
# ==========================================

print("\n--- FINAL REQUIREMENT CHECK ---")

print(
    "Model file exists:",
    os.path.exists(model_path)
)

print(
    "Test scores file exists:",
    os.path.exists("outputs/test_scores.csv")
)

print(
    "Number of test rows:",
    len(test_scores)
)

print(
    "Required columns:",
    test_scores.columns.tolist()
)

print("\nTASK 7 COMPLETED!")
