
# Tata Play Subscriber Retention & Support Copilot

## Part A – Data Foundation

### 1. Environment Setup
- Created a Python virtual environment.
- Installed the required libraries.
- Generated the raw datasets using `generate_data.py`.

### 2. Data Audit
Audited the subscribers and recharges datasets.
Checked:
- Dataset shape
- Data types
- Missing values and percentages
- Duplicate rows
- Distinct IDs and invalid values

### 3. Data Cleaning
- Removed exact duplicate rows.
- Standardised subscriber city names.
- Cleaned subscriber age and auto-renew values.
- Cleaned recharge status and amount values.
- Parsed recharge dates.
- Kept the plans table unchanged.

### 4. Database Storage
Stored the three cleaned tables in SQLite:
`data/tataplay.db`

Tables:
- subscribers
- recharges
- plans

### 5. SQL Queries

Four queries are stored in `sql/queries.sql`.

- Q1: Revenue by plan.
Results:
- Premium: Revenue 1,471,199; Average 860.35; Subscribers 339
- Standard HD: Revenue 1,283,471; Average 645.61; Subscribers 407
- Premium Plus: Revenue 1,262,398; Average 1,075.30; Subscribers 228
- Standard: Revenue 1,323,622; Average 492.60; Subscribers 559
- Basic: Revenue 782,554; Average 326.61; Subscribers 493
- Basic Lite: Revenue 334,329; Average 224.83; Subscribers 298


- Q2: Subscribers who never successfully recharged.
- Q3: Ranking subscribers within each city.
Subscribers with RANK() = 1 by city:
- Bengaluru: 100
- Chennai: 10
- Delhi: 5
- Hyderabad: 5
- Kolkata: 2
- Mumbai: 6
- Pune: 4

- Q4: Running total for subscriber TP00010.

Q2 uses a LEFT JOIN because it preserves subscribers even when they have no successful recharge. An INNER JOIN would exclude those subscribers.

Q4 returns 5 rows, and its final running total is ₹2,490.

## Part A Status
Data generation, auditing, Data cleaning, SQLite storage, and SQL query execution completed.

## Part B – Churn Prediction You Can Trust

### Task 1: Frame the Problem

**1. Business Problem**

The objective is to predict which subscribers are likely to cancel their subscriptions in April 2026 so that the retention desk can take action before they leave.

**2. Who Takes Action?**

The retention desk uses the prediction results to identify high-risk subscribers and offer suitable retention offers to encourage them to continue their subscriptions.

**3. Target Column**

The target column is `churned`.

**4. Type of Target**

This is a binary classification problem because the target contains two classes:

- `0` – Subscriber stays.
- `1` – Subscriber churns.

**5. Cost of Wrong Predictions**

There are two types of prediction errors:

| Prediction Error | Business Cost |
|---|---:|
| Missing a subscriber who actually leaves (False Negative) | INR 1,200 |
| Offering a retention deal to a subscriber who would have stayed (False Positive) | INR 300 |

**Business Objective:** Build a reliable churn prediction model that identifies subscribers likely to leave while minimizing the overall business cost of incorrect predictions.
### Task 2 – Build the Modelling Table, Split Data, and Find Leakage

#### 1. Recharge Feature Engineering

Joined the cleaned subscriber dataset with recharge information using `subscriber_id`.

Created three recharge features using recharge records up to 31 March 2026:

- `n_success_6m`: Number of successful recharges in the previous six months.
- `n_failed_6m`: Number of failed recharges in the previous six months.
- `recency_days`: Number of days between 31 March 2026 and the subscriber's last successful recharge.

Subscribers without recharge records were assigned 0 for both recharge counts. Missing recency values were retained when no successful recharge was available.

#### 2. Train, Validation and Test Split

Used stratified splitting to preserve the churn distribution.

- Random state: 42
- Test size: 20%
- Remaining data was split into training and validation sets.
- Training dataset: 1,440 rows
- Validation dataset: 480 rows
- Testing dataset: 480 rows

Saved the datasets in the `outputs/` directory.

#### 3. Leakage Detection

Identified the following columns as leakage features because they are not available at prediction time:

1. `closure_request_logged`
2. `next_cycle_recharge_inr`

These columns must not be used when training the final churn prediction model.

#### 4. Leakage Experiment

Trained a Random Forest classifier using:

- `n_estimators=100`
- `random_state=42`

Compared two experiments:

- Model A: Including both leakage columns.
- Model B: Excluding both leakage columns.

Evaluation metrics:

- Validation Accuracy
- Validation Churn-class F1 Score

The model with leakage features produces artificially high performance. The model without leakage features gives a more realistic estimate of performance.

#### 5. Conclusion

Leakage features provide information that would not be available when making real-world predictions. Therefore, they must be excluded from the final model to ensure reliable churn predictions.
# Part B – Customer Churn Prediction

## Task 3: Data Preparation and Preprocessing

### Objective
Prepare the customer dataset for machine learning by separating the data into training, validation, and testing datasets.

### Steps performed
- Loaded the cleaned customer churn dataset.
- Separated input features and target variable (`churned`).
- Created training, validation, and testing datasets.
- Identified numerical and categorical features.
- Excluded leakage columns from model training.
- Prepared the datasets for machine learning.

### Output files
- `outputs/train_data.csv`
- `outputs/validation_data.csv`
- `outputs/test_data.csv`

---

## Task 4: Baseline Model Development

### Objective
Develop baseline machine learning models to predict whether a customer will churn or continue using the service.

### Models implemented
1. Majority Class Baseline
2. Logistic Regression
3. Decision Tree Classifier
4. Random Forest Classifier

### Preprocessing techniques
- Missing value imputation.
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer for combining preprocessing steps.
- Scikit-learn Pipeline for model development.

### Baseline results

| Model | Accuracy / Training Accuracy | Validation F1 |
|---|---:|---:|
| Majority Baseline | 0.7865 | 0.0000 |
| Logistic Regression | 0.8281 | 0.5479 |
| Decision Tree | 1.0000 | 0.4918 |
| Random Forest | 1.0000 | 0.5517 |

### Conclusion
Logistic Regression and Random Forest performed better than the majority-class baseline. The Decision Tree and Random Forest showed signs of overfitting because their training accuracy was 1.0.

---

## Task 5: Hyperparameter Tuning and Cross-Validation

### Objective
Improve model performance by finding suitable hyperparameters using cross-validation.

### Techniques used
- StratifiedKFold Cross-Validation.
- GridSearchCV.
- F1-score as the evaluation metric.

### Logistic Regression tuning
- Parameter: C
- Values tested: 0.01, 0.1, 1, 10, 100.
- Best parameter: C = 0.1.

### Random Forest tuning
Parameters tested:
- n_estimators: 50, 100, 150.
- max_depth: 3, 4, 5, 6, 8.
- max_features: 3, 4, 5.

Total parameter combinations: 45.

### Best parameters

**Logistic Regression**
- Best C: 0.1

**Random Forest**
- max_depth: 8
- max_features: 5
- n_estimators: 150

### Conclusion
Cross-validation helped identify suitable model parameters and evaluate model consistency across different training folds.

---

## Task 6: Threshold Optimization and Business Cost Evaluation

### Objective
Select the best classification threshold based on business costs and evaluate the selected model using the test dataset.

### Business cost assumptions
- False Negative (FN) cost: INR 1,200.
- False Positive (FP) cost: INR 300.
- Threshold range: 0.10 to 0.90.
- Threshold step: 0.05.

### Best validation thresholds

| Model | Best Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.25 | INR 41,400 |
| Random Forest | 0.25 | INR 44,400 |

### Selected model

Logistic Regression was selected because it achieved the lowest validation cost.

- Selected threshold: 0.25.
- Validation cost: INR 41,400.

### Final test results

| Metric | Logistic Regression |
|---|---:|
| Threshold | 0.25 |
| True Negatives | 296 |
| False Positives | 81 |
| False Negatives | 20 |
| True Positives | 83 |
| Precision | 0.5061 |
| Recall | 0.8058 |
| F1 Score | 0.6217 |
| Total Cost | INR 48,300 |

### Business policy comparison

| Policy | Cost |
|---|---:|
| No Action | INR 1,23,600 |
| Offer Everybody | INR 1,13,100 |
| Selected Model | INR 48,300 |

### Final requirement verification

- Maximum allowed cost: INR 74,160.
- Actual test cost: INR 48,300.
- Minimum required recall: 0.55.
- Achieved recall: 0.8058.
- Minimum required F1: 0.50.
- Achieved F1: 0.6217.

**Result: All requirements satisfied!**

---

## Task 7: Model Explanation, Persistence and Test Predictions

### Objective
Explain the selected machine learning model, save the trained model, verify model loading, and generate predictions for the test dataset.

### Steps performed

1. Identified the important features using Random Forest feature importance.
2. Examined the logistic regression coefficients.
3. Saved the selected trained pipeline using Joblib.
4. Reloaded the saved model.
5. Verified that predictions matched after reloading.
6. Verified that predicted probabilities matched.
7. Generated churn probabilities for the test dataset.
8. Created the final test prediction CSV file.

### Model persistence

Saved model:

`outputs/churn_model.joblib`

### Model reload verification

- Model saved successfully.
- Predictions match: True.
- Probabilities match: True.

### Test prediction output

Generated file:

`outputs/test_scores.csv`

Required columns:
- `subscriber_id`
- `churn_probability`
- `churned`

Total test subscribers: 480.

### Final requirement verification

- Model file exists: True.
- Test scores file exists: True.
- Number of test rows: 480.
- Required columns are present.
- Model reload verification successful.

**Result: Task 7 completed successfully!**

---

## Part B Conclusion

Part B successfully completed the end-to-end customer churn prediction pipeline.

The project developed and evaluated multiple machine learning models to predict whether customers will continue their subscription or move to another service.

The following tasks were completed:

- Task 3: Data preparation and preprocessing.
- Task 4: Baseline model development.
- Task 5: Hyperparameter tuning and cross-validation.
- Task 6: Threshold optimization and business cost evaluation.
- Task 7: Model explanation, persistence, and test predictions.

**Final Selected Model:** Logistic Regression

**Final Test Results:**
- Threshold: 0.25
- Precision: 50.61%
- Recall: 80.58%
- F1 Score: 62.17%
- Total Business Cost: INR 48,300

The selected model satisfied all the final requirements. The trained model was saved successfully, reloaded, and verified. Test predictions were also generated and saved in `outputs/test_scores.csv`.

**Part B completed successfully!**
# Part C – Churn Prediction and Revenue at Risk

## 1. Overview

Part C focuses on predicting customer churn and estimating the revenue at risk for Tata DTH subscribers. It uses machine learning techniques to identify subscribers who are likely to churn and prioritize them for retention activities.

The work includes regression modelling, model evaluation, feature analysis, and revenue-at-risk calculation.

## 2. Task 3 – Next Cycle Recharge Prediction

### Objective
Predict the next-cycle recharge amount (`next_cycle_recharge_inr`) for subscribers who have not churned.

### Features Used

The following seven numerical features were selected:

1. `monthly_recharge_inr`
2. `tenure_months`
3. `hours_watched_per_week`
4. `hd_hours_per_week`
5. `sports_hours_per_week`
6. `channels_watched`
7. `support_calls_90d`

### Models Evaluated

Three regression models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression

### Model Pipeline

- StandardScaler was used for feature scaling.
- Ridge and Lasso hyperparameters were tuned using GridSearchCV.
- Five-fold cross-validation was used.
- Ridge alpha candidates: 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100.
- Model performance was evaluated using R², MAE, and RMSE.

### Selected Model

Ridge Regression was selected as the preferred model.

The best Ridge alpha obtained was **0.01**.

## 3. Task 4 – Revenue at Risk

### Objective

Identify the 15 subscribers with the highest estimated revenue at risk.

### Methodology

1. Recreated the original test split using `random_state=42`.
2. Recovered the original subscriber IDs for all 480 test records.
3. Trained the Ridge regression pipeline using non-churned subscribers.
4. Predicted next-cycle recharge amounts for all 480 test subscribers.
5. Combined the predicted recharge amounts with churn probabilities.
6. Added subscriber segment names.
7. Ranked subscribers based on revenue at risk.
8. Selected the top 15 subscribers.

### Revenue at Risk Formula

Revenue at risk was calculated using:

`Revenue at Risk = Churn Probability × Predicted Next Cycle Recharge`

### Final Output Columns

The final output file contains:

- `subscriber_id`
- `churn_probability`
- `predicted_next_recharge_inr`
- `revenue_at_risk_inr`
- `segment_name`
- `churned`

## 4. Task 4 Results

| Metric | Result |
|---|---:|
| Total test subscribers | 480 |
| Selected subscribers | 15 |
| Best Ridge alpha | 0.01 |
| Ridge CV R² | 0.9941 |
| Total revenue at risk (Top 15) | ₹10,482.40 |
| Actual churners in Top 15 | 12 |
| Actual churner percentage | 80% |

## 5. Output Files

The following output files were generated:

| File | Description |
|---|---|
| `outputs/retention_priority.csv` | Top 15 subscribers ranked by revenue at risk |
| `outputs/test_data.csv` | Test dataset containing 480 records |
| `outputs/test_scores.csv` | Churn probabilities and actual churn labels |
| `outputs/segments.csv` | Subscriber segment assignments |

## 6. How to Run

Run the Task 4 script from the project root directory:

```bash
python partc_task4_revenue.py
```

The script generates:

```text
outputs/retention_priority.csv
```

## 7. Conclusion

Part C successfully developed a Ridge regression model to predict next-cycle recharge amounts and combined these predictions with churn probabilities to estimate revenue at risk.

The analysis identified the 15 highest-priority subscribers, representing an estimated total revenue at risk of **₹10,482.40**. Among these subscribers, 12 were actual churners.

This analysis helps prioritize customer retention efforts by identifying subscribers with potentially high revenue impact.