# Bank Marketing Practice — Project Summary

## 1. Project Objective

Build a machine-learning propensity model for the UCI Bank Marketing dataset to identify customers who are most likely to subscribe to a term deposit.

The project focuses on **campaign targeting**, so evaluation is not limited to classification accuracy. Ranking quality and the ability to capture subscribers within the top portion of customers are important.

## 2. Dataset

Primary dataset: `bank-additional-full.csv`

- 41,188 observations
- 20 input variables
- Target: `y`

The dataset contains customer-level attributes, previous campaign information, and macroeconomic indicators.

### Leakage consideration

`duration` represents the duration of the current contact. Because it is only known during/after the call, it should be excluded when the model is intended for **pre-call targeting**.

Other variables should be assessed according to whether they would have been available at the time of targeting.

## 3. Project Workflow

```text
01_eda.ipynb
      ↓
02_preprocessing.ipynb
      ↓
03_baseline_models.ipynb
      ↓
04_fine_tuning.ipynb
      ↓
05_campaign_targeting.ipynb
      ↓
06_final_evaluation.ipynb
      ↓
07_recommendations.ipynb
```

## 4. Exploratory Data Analysis

EDA covers:

- Dataset structure and data types
- Missing values
- Unique values
- Numerical distributions
- Categorical distributions
- Target distribution
- Subscription rate by category
- Outlier analysis
- Feature relationships
- Leakage audit

Categorical analysis includes both category counts and subscription rate.

## 5. Macroeconomic Features

| Feature | Description |
|---|---|
| `emp.var.rate` | Employment variation rate; quarterly macroeconomic indicator |
| `cons.price.idx` | Consumer Price Index; monthly macroeconomic indicator |
| `cons.conf.idx` | Consumer Confidence Index; monthly macroeconomic indicator |
| `euribor3m` | 3-month Euribor interest rate; daily indicator |
| `nr.employed` | Overall number of employed people; quarterly macroeconomic indicator |

These are **context-level variables**, not individual customer characteristics. They can repeat across many customers because customers contacted during the same economic period may have the same macroeconomic values.

## 6. Feature Engineering

Binary indicators were created for historical-contact information:

```python
df3["pdays_flag"] = (df3["pdays"] != 999).astype(int)
df3["previos_flag"] = (df3["previous"] > 0).astype(int)
```

Interpretation:

- `pdays_flag = 1`: customer was contacted previously
- `pdays_flag = 0`: no previous contact (`pdays = 999`)
- `previos_flag = 1`: customer had previous contacts
- `previos_flag = 0`: no previous contacts

A `quarter` feature can also be derived from `month`:

```python
quarter_map = {
    "jan": "Q1", "feb": "Q1", "mar": "Q1",
    "apr": "Q2", "may": "Q2", "jun": "Q2",
    "jul": "Q3", "aug": "Q3", "sep": "Q3",
    "oct": "Q4", "nov": "Q4", "dec": "Q4"
}

df3["quarter"] = df3["month"].map(quarter_map)
```

## 7. IV and WoE Analysis

Information Value (IV) and Weight of Evidence (WoE) are calculated using the training data.

The project uses:

```text
WoE = ln(Non-Event Distribution / Event Distribution)
```

where:

- Event = subscription (`y = yes`)
- Non-Event = non-subscription (`y = no`)

### Event Distribution

```text
Events in bin / Total Events
```

with a `0.5` smoothing adjustment in the implemented calculation.

### Non-Event Distribution

```text
Non-Events in bin / Total Non-Events
```

also with `0.5` smoothing.

### Bin IV

```text
Bin IV =
(Non-Event Distribution - Event Distribution) × WoE
```

### Feature IV

```text
Feature IV = Sum of Bin IV across all bins
```

The IV/WoE report is exported as:

```text
reports/iv_woe_report.csv
```

It contains:

- Feature
- Feature IV
- Bin
- Total
- Events
- Non-Events
- Event Distribution
- Non-Event Distribution
- WoE
- Bin IV

A `TOTAL IV` row is added after the bins belonging to each feature.

## 8. IV Interpretation

General IV interpretation used as a heuristic:

| IV | Interpretation |
|---:|---|
| < 0.02 | Little/no predictive signal |
| 0.02–0.10 | Weak |
| 0.10–0.30 | Moderate |
| 0.30–0.50 | Strong |
| > 0.50 | Very strong; investigate carefully |

High IV does not automatically mean a feature should be removed. High values should be investigated for leakage, temporal effects, correlated macroeconomic variables, regime effects, and stability.

## 9. Preprocessing

### Numerical features

- Median imputation
- No scaling for tree models
- StandardScaler for Logistic Regression

### Categorical features

- Most-frequent imputation
- One-hot encoding
- `handle_unknown='ignore'`
- `drop='first'`

Separate preprocessing pipelines are used for Logistic Regression and tree-based models.

```text
Tree models:
Imputation → One-Hot Encoding

Logistic Regression:
Imputation → Scaling → One-Hot Encoding
```

The raw train/validation/test splits are saved as:

```text
X_train.csv
X_val.csv
X_test.csv
y_train.csv
y_val.csv
y_test.csv
```

## 10. Train / Validation / Test Strategy

```text
TRAIN
  ↓
Cross-validation / tuning
  ↓
VALIDATION
  ↓
Final model selection
  ↓
TEST
  ↓
Final evaluation
```

The test set remains untouched until final evaluation.

Five-fold stratified cross-validation is used:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

## 11. Baseline Models

The baseline models are:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

Main evaluation metrics:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

ROC-AUC is useful for overall ranking performance, while campaign-specific metrics are used for targeting decisions.

## 12. Cross-Validation and Stability

Cross-validation provides an estimate of how consistently a model performs across folds.

Important quantities:

- Mean CV ROC-AUC
- Standard deviation of CV ROC-AUC
- Validation ROC-AUC
- Training-to-CV gap

A small CV standard deviation indicates more consistent performance across folds.

A small difference between CV and separate validation performance provides additional evidence of consistency.

Random CV does not establish temporal stability. A chronological or out-of-time evaluation is more appropriate for assessing performance across campaign periods.

## 13. Baseline Results

Approximate results observed:

| Model | CV ROC-AUC | Validation ROC-AUC |
|---|---:|---:|
| Random Forest | 0.7740 | 0.7828 |
| XGBoost | 0.7925 | 0.8069 |

XGBoost was selected as the current preferred baseline because it showed stronger ranking performance and stronger top-K campaign capture.

## 14. Campaign Targeting

Customers are ranked from highest to lowest predicted probability and evaluated in 5% increments:

```text
Top 5%
Top 10%
Top 15%
Top 20%
...
Top 100%
```

### Precision@K

```text
Subscribers in top K / Customers in top K
```

### Recall@K / Capture Rate

```text
Subscribers in top K / Total subscribers
```

### Lift@K

```text
Precision@K / Overall subscription rate
```

Lift compares model targeting against random selection. It is not itself a comparison between model versions; models are compared by their Lift@K values.

## 15. XGBoost vs Random Forest Campaign Results

In the top three 5% buckets:

```text
Random Forest:
177 + 122 + 81 = 380 subscribers

XGBoost:
195 + 130 + 84 = 409 subscribers
```

Approximate cumulative capture:

```text
Random Forest: 41.00%
XGBoost:      44.12%
```

XGBoost therefore captured more subscribers in the highest-ranked portion and showed stronger lift in the top buckets.

## 16. KS Statistic

KS measures the maximum separation between cumulative Event and Non-Event distributions when customers are ranked by predicted probability:

```text
KS = max(|Cumulative Event Rate - Cumulative Non-Event Rate|)
```

The XGBoost KS curve reached its maximum at approximately the 20% mark.

This makes the top 20% a **potential targeting cutoff**, but KS alone should not determine campaign size. Final targeting should also consider campaign capacity, cost per contact, expected response, lift, and incremental benefit.

## 17. XGBoost Hyperparameter Tuning

Optuna is used to tune XGBoost. The objective is:

```text
Mean 5-fold CV ROC-AUC
```

Current search space:

```python
params = {
    "n_estimators": trial.suggest_int(
        "n_estimators", 50, 200, step=10
    ),

    "learning_rate": trial.suggest_float(
        "learning_rate", 0.01, 0.2, log=True
    ),

    "max_depth": trial.suggest_int(
        "max_depth", 3, 7
    ),

    "min_child_weight": trial.suggest_int(
        "min_child_weight", 1, 10
    ),

    "subsample": trial.suggest_float(
        "subsample", 0.6, 1.0
    ),

    "colsample_bytree": trial.suggest_float(
        "colsample_bytree", 0.6, 1.0
    ),

    "gamma": trial.suggest_float(
        "gamma", 0, 5, step=0.5
    ),

    "reg_alpha": trial.suggest_float(
        "reg_alpha", 0.1, 10, log=True
    ),

    "reg_lambda": trial.suggest_float(
        "reg_lambda", 1e-3, 10, log=True
    )
}
```

Integer parameters use discrete search. Learning rate and regularization parameters use logarithmic search. `subsample` and `colsample_bytree` are searched continuously.

## 18. Optuna Diagnostics

The tuning process records:

- Trial number
- Current CV ROC-AUC
- Best CV ROC-AUC
- Best trial
- Hyperparameters
- Train ROC-AUC
- CV ROC-AUC
- Train KS
- CV KS
- AUC gap
- KS gap

Example outputs:

```text
outputs/
├── optuna_xgb_trials_06.csv
├── optuna_optimization_history.png
└── optuna_parallel_coordinate.png
```

The optimization objective remains CV ROC-AUC. KS is retained as a secondary diagnostic.

## 19. Overfitting Checks

```text
AUC Gap = Train ROC-AUC - CV ROC-AUC

KS Gap = Train KS - CV KS
```

Large positive gaps can indicate overfitting.

## 20. Key Project Principles

- Do not optimize for accuracy alone; this is a campaign-targeting problem.
- Do not use the test set for tuning.
- Do not automatically remove high-IV features.
- Do not automatically merge categories based only on subscription rate.
- Use WoE, IV contribution, sample size, business meaning, and validation performance when considering category grouping.
- Treat macroeconomic variables as economic context rather than customer attributes.
- Do not use `duration` for pre-call targeting because it is post-contact information.
- Use chronological/out-of-time evaluation when assessing temporal robustness.

## 21. Current Direction

```text
EDA
 ↓
Leakage audit
 ↓
IV / WoE analysis
 ↓
Preprocessing
 ↓
Baseline model comparison
 ↓
XGBoost selection
 ↓
Optuna hyperparameter tuning
 ↓
Validation campaign analysis
 ↓
Top-K / Lift / KS analysis
 ↓
Final test evaluation
 ↓
Business recommendations
```

The final model should be selected using both **statistical performance and campaign usefulness**, with particular attention to the ability to identify a high proportion of subscribers within a practical targeting population.
