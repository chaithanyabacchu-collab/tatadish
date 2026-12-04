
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