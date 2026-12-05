from sklearn.model_selection import StratifiedKFold, GridSearchCV
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load datasets
train = pd.read_csv("outputs/train_data.csv")
validation = pd.read_csv("outputs/validation_data.csv")

X_train = train.drop(columns=["churned"])
y_train = train["churned"]

X_val = validation.drop(columns=["churned"])
y_val = validation["churned"]

# 2. Define features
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

# 3. Create preprocessing pipeline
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

# 4. Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

print("\n--- MAJORITY CLASS BASELINE ---")
print("Accuracy:", accuracy_score(y_val, baseline_pred))
print("Churn F1:", f1_score(y_val, baseline_pred, zero_division=0))

# 5. Logistic Regression
logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_pred = logistic_model.predict(X_val)

print("\n--- LOGISTIC REGRESSION ---")
print("Accuracy:", accuracy_score(y_val, logistic_pred))
print("Precision:", precision_score(y_val, logistic_pred, zero_division=0))
print("Recall:", recall_score(y_val, logistic_pred, zero_division=0))
print("F1 Score:", f1_score(y_val, logistic_pred, zero_division=0))

# 6. Decision Tree
tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_pred = tree_model.predict(X_train)
tree_val_pred = tree_model.predict(X_val)

print("\n--- DECISION TREE ---")
print("Training Accuracy:", accuracy_score(y_train, tree_train_pred))
print("Validation F1:", f1_score(y_val, tree_val_pred, zero_division=0))

# 7. Random Forest
forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

forest_model.fit(X_train, y_train)

forest_train_pred = forest_model.predict(X_train)
forest_val_pred = forest_model.predict(X_val)

print("\n--- RANDOM FOREST ---")
print("Training Accuracy:", accuracy_score(y_train, forest_train_pred))
print("Validation F1:", f1_score(y_val, forest_val_pred, zero_division=0))

print("\nTASK 4 BASELINE MODELS COMPLETED!")


from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd


# 8. Decision Tree Depth Analysis

results = []

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    val_predictions = depth_model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions,
        zero_division=0
    )

    results.append({
        "Max Depth": depth,
        "Training Accuracy": train_accuracy,
        "Validation F1": val_f1
    })

results_df = pd.DataFrame(results)

print("\n--- DECISION TREE DEPTH ANALYSIS ---")
print(results_df.to_string(index=False))

best_row = results_df.loc[
    results_df["Validation F1"].idxmax()
]

print("\nBest depth:", best_row["Max Depth"])
print("Best validation F1:", best_row["Validation F1"])

print("\nTASK 4 OVERFITTING ANALYSIS COMPLETED!")
