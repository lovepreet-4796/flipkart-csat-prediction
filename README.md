# Flipkart Customer Satisfaction (CSAT) Prediction

A classification project that flags support tickets likely to end with an unhappy customer (CSAT 1 to 3).

## Problem
Flipkart handles support tickets through calls, outcalls and email. The goal is to understand what affects customer satisfaction and to warn the team early, using only information available before the survey is filled.

## Data
`Customer_support_data.csv`: 85,907 tickets and 20 columns, covering about 5 weeks in 2023. Only 17.5% of customers are unhappy, so the classes are imbalanced.

## Approach
- Data cleaning, feature engineering, EDA with 20 charts and 3 hypothesis tests
- 80/20 train-test split, with preprocessing inside a scikit-learn Pipeline
- Logistic Regression, Random Forest and XGBoost, tuned with cross-validation
- Survey-only fields (remarks, survey delay) kept out of the main model to avoid data leakage

## Key findings
- Unhappy rate is 11% when the response comes within 5 minutes and 32% after more than 4 hours. This is a link, not proof of cause.
- Email has the highest unhappy rate (26.5%).
- Expensive products such as furniture and mobiles have higher unhappy rates.
- Unhappy rates differ across managers and supervisors (ticket mix is not adjusted for).

## Results
Final model: **Logistic Regression** (threshold 0.512). The three models were practically tied, so the simplest was chosen.

| Test metric | Score |
|---|---|
| ROC AUC | 0.70 |
| Recall | 0.59 |
| Precision | 0.29 |
| F1 | 0.39 |

The performance is modest. Use the model to prioritise tickets, not to make automatic decisions.

## How to run
1. Open `Flipkart_CSAT_Prediction_lovepreet.ipynb` in Google Colab.
2. Upload `Customer_support_data.csv` to the Colab files panel.
3. Select **Runtime → Restart session and run all**.

Libraries: joblib, matplotlib, nltk, numpy, pandas, scikit-learn, scipy, seaborn, xgboost.

## Author
Lovepreet Singh
