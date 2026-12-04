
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
