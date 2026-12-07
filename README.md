# Financial-Stress
PREDICTING LIQUIDITY STRESS USING MOBILE MONEY TRANSACTION DATA
# Abstract
This project investigates whether mobile money transaction behaviour can be used to identify customers who are likely to experience liquidity stress within the next 30 days. The task uses six months of mobile money transaction history and frames the problem as a supervised binary classification task. The supplied Python implementation loads separate training and test datasets, creates customer grouping identifiers, engineers transaction and account-balance features, and builds a preprocessing and Logistic Regression pipeline. Numerical variables are transformed using a signed logarithmic transformation and standardised, while categorical variables are one-hot encoded. Model validation uses five-fold GroupKFold cross-validation and out-of-fold predicted probabilities, with ROC-AUC calculated as a validation metric. The implementation also selects a classification threshold by maximising F1-score and produces a test prediction file containing a class prediction and probability. The project description specifies a challenge score based on Log Loss (60%) and ROC-AUC (40%). The supplied code does not include printed metric outputs or the underlying data files, so this report describes the implemented methodology without inventing performance results.

# Introduction
Mobile money plays an important role in everyday financial activity across Africa. Individuals and small businesses use it to receive income, transfer funds, pay bills, deposit and withdraw money, and manage routine expenses. Changes in these transaction patterns may provide useful signals about a customer's financial condition.

# Project Background
The project is based on the challenge question: “Can you use mobile money transactions to spot early signs of financial hardship?” It aims to use six months of customer transaction history to predict the binary target variable liquidity_stress_next_30d, which indicates whether a customer is likely to experience liquidity stress in the next 30 days.

# Problem Statement
Financial institutions may not identify emerging customer liquidity difficulties early enough when relying only on conventional indicators or manual review. The project addresses this problem by developing a machine learning model that analyses historical mobile money activity and estimates the probability of future liquidity stress.

# Aim and Objectives
The aim is to develop a classification model that predicts the likelihood of customer liquidity stress within the next 30 days using six months of mobile money transaction history.
  1. Load, Inspect, and Explore the training and test datasets.
  2. Clean the dataset i.e identify missing data, imbalance, etc.
  3. Engineer transaction activity, balance, and cash-flow features.
  4. Preprocess numerical and categorical variables for machine learning.
  5. Train a Logistic Regression classification model.
  6. Validate model predictions using five-fold GroupKFold cross-validation.
  7. Assess predictive performance using metrics relevant to the challenge, particularly Log Loss and ROC-AUC.
  8. Generate probability estimates and a prediction output for the test dataset.

# Data
> In Colab the data is read from `/content/drive/MyDrive/Project DSA/`. Adjust the paths if you run it locally.
 
---
 

 
| File | Description |
|---|---|
| `Train.csv` | Labelled customer records, including the target `liquidity_stress_next_30d` |
| `Test.csv` | Unlabelled customer records to score |
