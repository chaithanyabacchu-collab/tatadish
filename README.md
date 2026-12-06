
# Tata Play Subscriber Retention & Support Copilot
## Overview

This project develops a data-driven subscriber retention and customer support copilot for Tata Play.

The project is divided into four parts:

- **Part A – Data Foundation:** Data generation, auditing, cleaning, SQLite database creation and SQL analysis.
- **Part B – Churn Prediction:** Feature engineering, preprocessing, model training, evaluation, threshold optimization and model explanation.
- **Part C – Subscriber Segmentation and Revenue Analysis:** Customer segmentation, next-cycle recharge prediction and revenue-at-risk prioritization.
- **Part D – Support Copilot:** Ticket classification, structured information extraction, policy retrieval and personalized retention briefs.

The project uses Python, Pandas, Scikit-learn, SQLite, ChromaDB, Sentence Transformers and Pydantic. The LLM experiments use the supplied offline mock LLM by default.

## Reproduce

Run the following commands from the repository root after cloning the repository.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Generate and prepare the data

```powershell
python generate_data.py
python audit_raw.py
python clean_subscribers.py
python clean_recharges.py
python clean_tickets.py
python store_db.py
python run_queries.py
```

### 4. Part B – Churn prediction

```powershell
python build_churn_features.py
python prepare_churn_data.py
python preprocess_model.py
python task4_models.py
python task5_tuning.py
python task6_threshold.py
python task7_explain.py
```

### 5. Part C – Segmentation and revenue analysis

```powershell
python partc_task1_kmeans.py
python partc_task2_segments.py
python partc_task3_spend.py
python partc_task4_revenue.py
```

### 6. Part D – Support copilot

```powershell
python partd_task2_classification.py
python partd_task3_extraction.py
python partd_task_4_retraival.py
python copilot.py
```

All LLM tasks run in offline mock mode by default. Live mode requires the appropriate environment variables and API credentials.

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

## Part D — Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

### Task 1: Reliable LLM Client

Implemented `llm_client.py` to provide a common interface for communicating with the offline mock LLM and a configurable live API.

Key features:
- Supports mock and live modes through the `LLM_MODE` environment variable.
- Uses `LLM_API_KEY` for live API authentication.
- Handles HTTP errors, including 400, 401, 404 and unexpected status codes.
- Retries HTTP 429 rate-limit responses using exponential backoff.
- Detects truncated responses using the `finish_reason` field.
- Supports configurable temperature and maximum token limits.

Testing:
- Verified successful mock responses.
- Verified missing authorization and incorrect URL error handling.
- Verified token-limit warning behaviour.
- Tested conversation history and memory-related prompts.
- Tested 30 successful requests. The mock returned three rate-limit responses, which were successfully recovered through retries, resulting in 33 total API calls.

### Task 2: Prompt Classification

Implemented `partd_task2_classification.py` to classify customer support tickets into four categories:

- Billing
- Signal
- Plan Change
- Cancellation

The experiment compared three prompting strategies:
1. Weak prompting
2. Zero-shot prompting
3. Few-shot prompting using the supplied examples

Dataset summary:
- Total tickets: 150
- Readable tickets: 146
- Unreadable tickets: 4
- Few-shot examples: 13

Results:

| Prompting strategy | Valid predictions | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompting | 0/146 | 0/146 | 0.00% |
| Zero-shot | 146/146 | 123/146 | 84.25% |
| Few-shot | 146/146 | 142/146 | 97.26% |

Few-shot prompting achieved the best classification accuracy. Providing labelled examples helped the model understand the expected output categories and improved classification consistency.

Output: `outputs/ticket_classification.csv`

### Task 3: Structured Ticket Extraction

Implemented `partd_task3_extraction.py` to extract structured information from support tickets using Pydantic validation.

The extraction schema includes:
- Subscriber ID
- Issue category
- Urgency
- Refund request indicator

Validation and error-handling features:
- Validates extracted responses using Pydantic.
- Detects invalid JSON and schema validation errors.
- Sends one corrective retry with validation feedback.
- Sends unsuccessful records for manual review instead of accepting invalid output.

Results:

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Successful first attempts | 118 |
| Successful retry attempts | 28 |
| Manual review required | 4 |
| Total valid extractions | 146 |

Overall, 146 out of 150 tickets were successfully extracted and validated, giving a validation success rate of 97.33%.

Additional observations:
- Refund requests identified: 31
- Missing subscriber IDs: 75
- Total mock API calls: 204

Output: `outputs/ticket_extractions.jsonl`

### Task 4: Policy Retrieval and Grounded Answers

Implemented `partd_task_4_retraival.py` using ChromaDB and the Sentence Transformers `all-MiniLM-L6-v2` embedding model.

The system retrieves relevant policy information from the supplied policy documents and uses the retrieved context to generate grounded answers.

Implementation:
- Split policy documents into chunks.
- Generated vector embeddings.
- Stored embeddings in a ChromaDB collection.
- Used cosine similarity for retrieval.
- Used a similarity threshold of 0.32.
- Evaluated answers against answerable and unanswerable questions.
- Compared the main chunk configuration with a smaller chunk configuration and a keyword baseline.

Main configuration: 400-character chunks with 60-character overlap.

| Metric | Result |
|---|---:|
| Number of chunks | 13 |
| Answerable questions retrieved at Top-1 | 12/12 |
| Answerable questions retrieved at Top-3 | 12/12 |
| Grounded facts | 12/12 |
| Correct unanswerable fallbacks | 4/4 |
| Mean answerable similarity | 0.5135 |

Chunk-size comparison:

| Metric | 400/60 chunks | 200/30 chunks |
|---|---:|---:|
| Number of chunks | 13 | 25 |
| Top-1 retrieval | 12/12 | 12/12 |
| Top-3 retrieval | 12/12 | 12/12 |
| Grounded answers | 12/12 | 8/12 |
| Unanswerable fallbacks | 4/4 | 3/4 |

The keyword baseline achieved 11/12 on the answerable questions.

The main 400/60 configuration provided reliable retrieval and grounded responses on the evaluation set. The smaller chunk configuration retrieved relevant documents but produced fewer grounded answers, demonstrating that retrieval quality alone does not guarantee answer quality.

Output: `outputs/policy_retrieval_eval.csv`

### Task 5: Retention Copilot

Implemented `partd_task5_retention.py` to generate personalised retention briefs for the 15 highest-priority subscribers identified in Part C.

The script:
1. Reads subscriber and recharge information from the SQLite database.
2. Rebuilds the required subscriber features.
3. Loads the trained churn prediction model.
4. Scores the priority subscribers.
5. Assigns churn risk bands.
6. Retrieves relevant retention policies using ChromaDB.
7. Generates retention recommendations using the mock LLM.
8. Validates the generated briefs using Pydantic and consistency checks.

Model validation:
- Priority subscribers processed: 15
- Churn probabilities matching the Part C priority list: 15/15
- Validated retention briefs: 15
- Manual review required: 0

Risk band distribution:

| Risk band | Subscribers |
|---|---:|
| High | 15 |
| Medium | 0 |
| Low | 0 |

Recommended action distribution:

| Recommended action | Count |
|---|---:|
| Free add-on pack for 2 months | 7 |
| Loyalty discount of 15% on the next three recharges | 5 |
| Auto-renew setup call and 7-day grace extension | 3 |

The generated briefs use retrieved retention policy context to support their recommendations. Each brief is validated before being saved.

Output: `outputs/retention_briefs.jsonl`

### Part D Summary

All five Part D tasks were implemented and executed successfully.

The project demonstrates:
- Reliable LLM API handling and retry logic.
- Improved classification through few-shot prompting.
- Structured extraction with Pydantic validation.
- Policy retrieval using vector embeddings and ChromaDB.
- Grounded answers with fallback handling.
- Personalised, policy-based retention recommendations.

All LLM experiments were run using the supplied offline mock LLM. Live API access is optional and requires the appropriate environment configuration.
## Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** The project uses generated subscriber and recharge data, which may not fully represent real-world customer behaviour.
2. **Fixed observation window:** Recharge features use a fixed six-month observation period ending on 31 March 2026.
3. **Deterministic mock LLM:** The offline mock LLM is useful for testing API handling, prompting and validation, but its outputs do not represent the full behaviour of a production language model.
4. **Limited policy evaluation dataset:** Retrieval performance is evaluated using a relatively small set of policy questions.
5. **Retention recommendations:** The copilot generates recommendations based on available subscriber features and retrieved policy context. These recommendations require business approval before real-world use.

### Next Steps

- Evaluate the churn model on additional time periods and real-world data.
- Monitor model performance and recalibrate thresholds as subscriber behaviour changes.
- Expand the policy evaluation dataset with more questions and edge cases.
- Test retrieval and generation with a production LLM.
- Integrate human approval and monitoring into the retention recommendation workflow.
- Evaluate the impact of retention offers through controlled experiments.