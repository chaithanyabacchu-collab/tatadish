
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV

# 1. Load training dataset only
train = pd.read_csv("outputs/train_data.csv")

X_train = train.drop(columns=["churned"])
y_train = train["churned"]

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

# 3. Preprocessing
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

# 4. Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 5. Logistic Regression pipeline
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("\n--- LOGISTIC REGRESSION TUNING ---")
print("Combinations:", len(logistic_search.cv_results_["params"]))
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", logistic_search.best_score_)

logistic_std = logistic_search.cv_results_[
    "std_test_score"
][logistic_search.best_index_]

print("Standard deviation:", logistic_std)

# 6. Random Forest pipeline
forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

forest_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    forest_pipeline,
    forest_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

print("\n--- RANDOM FOREST TUNING ---")
print("Combinations:", len(forest_search.cv_results_["params"]))
print("Model fits:", len(forest_search.cv_results_["params"]) * 5)
print("Best parameters:", forest_search.best_params_)
print("Best CV F1:", forest_search.best_score_)

forest_std = forest_search.cv_results_[
    "std_test_score"
][forest_search.best_index_]

print("Standard deviation:", forest_std)

print("\nTASK 5 HYPERPARAMETER TUNING COMPLETED!")
