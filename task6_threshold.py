
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. LOAD DATASETS
# ==========================================

train = pd.read_csv("outputs/train_data.csv")
validation = pd.read_csv("outputs/validation_data.csv")
test = pd.read_csv("outputs/test_data.csv")

X_train = train.drop(columns=["churned"])
y_train = train["churned"]

X_val = validation.drop(columns=["churned"])
y_val = validation["churned"]

X_test = test.drop(columns=["churned"])
y_test = test["churned"]


# ==========================================
# 2. DEFINE FEATURES
# ==========================================

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]


# ==========================================
# 3. PREPROCESSING PIPELINE
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================
# 4. CREATE TUNED MODELS
# ==========================================

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=0.1,
            max_iter=1000
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            max_features=5,
            random_state=42
        ))
    ])
}


# ==========================================
# 5. TRAIN MODELS
# ==========================================

for name, model in models.items():
    model.fit(X_train, y_train)

print("\nMODELS TRAINED SUCCESSFULLY!")


# ==========================================
# 6. DEFINE BUSINESS COST
# ==========================================

FN_COST = 1200
FP_COST = 300

thresholds = np.round(
    np.arange(0.10, 0.91, 0.05), 2
)


# ==========================================
# 7. FIND BEST THRESHOLD ON VALIDATION
# ==========================================

best_thresholds = {}
validation_costs = {}

for name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        total_cost = (
            FN_COST * fn +
            FP_COST * fp
        )

        results.append({
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Total Cost": total_cost
        })

    results_df = pd.DataFrame(results)

    best_row = results_df.loc[
        results_df["Total Cost"].idxmin()
    ]

    best_thresholds[name] = best_row["Threshold"]
    validation_costs[name] = best_row["Total Cost"]

    print("\n================================")
    print(name)
    print("VALIDATION THRESHOLD ANALYSIS")
    print("================================")

    print(results_df.to_string(index=False))

    print("\nBest Threshold:",
          best_thresholds[name])

    print("Minimum Validation Cost: INR",
          validation_costs[name])


# ==========================================
# 8. SELECT MODEL USING VALIDATION COST
# ==========================================

selected_model_name = min(
    validation_costs,
    key=validation_costs.get
)

print("\n================================")
print("SELECTED MODEL")
print("================================")

print("Model:", selected_model_name)

print("Threshold:",
      best_thresholds[selected_model_name])

print("Validation Cost: INR",
      validation_costs[selected_model_name])


# ==========================================
# 9. EVALUATE ON TEST DATA
# ==========================================

print("\n================================")
print("FINAL TEST EVALUATION")
print("================================")

test_results = {}

for name, model in models.items():

    threshold = best_thresholds[name]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    total_cost = (
        FN_COST * fn +
        FP_COST * fp
    )

    test_results[name] = {
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Total Cost": total_cost
    }

    print("\nMODEL:", name)
    print("Threshold:", threshold)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Total Cost: INR", total_cost)


# ==========================================
# 10. BUSINESS POLICY COMPARISON
# ==========================================

number_of_churners = int(y_test.sum())

no_action_cost = FN_COST * number_of_churners

offer_everybody_cost = FP_COST * (
    len(y_test) - number_of_churners
)

print("\n================================")
print("BUSINESS POLICY COMPARISON")
print("================================")

print("No Action Cost: INR", no_action_cost)

print("Offer Everybody Cost: INR",
      offer_everybody_cost)


# ==========================================
# 11. FINAL MODEL REQUIREMENTS
# ==========================================

selected_results = test_results[selected_model_name]

print("\n================================")
print("FINAL REQUIREMENT CHECK")
print("================================")

cost_limit = 0.60 * no_action_cost

print("Maximum Allowed Cost: INR", cost_limit)

print("Actual Test Cost: INR",
      selected_results["Total Cost"])

print("Recall:", selected_results["Recall"])

print("F1 Score:", selected_results["F1"])

if (
    selected_results["Total Cost"] <= cost_limit
    and selected_results["Recall"] >= 0.55
    and selected_results["F1"] >= 0.50
):
    print("\nALL REQUIREMENTS SATISFIED!")
else:
    print("\nSOME REQUIREMENTS NOT SATISFIED.")

print("\nTASK 6 COMPLETED!")
