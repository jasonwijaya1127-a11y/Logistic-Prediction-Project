# Logistic-Prediction-Project
Logistic Regression Prediction -->>
# Clinical Classification Pipeline with Logistic Regression

An end-to-end machine learning workflow built with `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`) and `LogisticRegression`, evaluated using 5-fold stratified cross-validation.

## Overview

This notebook demonstrates a clean, leakage-safe preprocessing and classification pipeline on tabular clinical data (`data.csv`):

- **Data Cleaning & Missing Value Audit:** Standardizes column names, converts `?` placeholders to `NaN`, inspects missingness across features, and drops high-missingness columns (`ca`, `thal`, `slope`) prior to modeling.
- **Preprocessing Pipeline (`ColumnTransformer`):**
  - **Numerical features** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): Median imputation (`SimpleImputer(strategy="median")`) followed by standardization (`StandardScaler`).
  - **Categorical features** (`sex`, `cp`, `fbs`, `restecg`, `exang`): Mode imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).
- **Model & Validation:** Fits a `LogisticRegression(max_iter=1000)` classifier and evaluates generalization using 5-fold `StratifiedKFold` (`shuffle=True`, `random_state=50`).
- **Inference:** Demonstrates batch predictions (`predict` and `predict_proba`) on sample patient profiles.

## Cross-Validation Results

Evaluated across 5 stratified folds (`scoring="accuracy"`):

| Metric / Fold | Score |
| :--- | :--- |
| **Mean CV Accuracy** | **0.8436** |
| Fold 1 | 0.8305 |
| Fold 2 | 0.9153 |
| Fold 3 | 0.8136 |
| Fold 4 | 0.7966 |
| Fold 5 | 0.8621 |

## Tech Stack

- **Python** (`numpy`, `pandas`)
- **scikit-learn** (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`, `StratifiedKFold`, `cross_val_score`)
- **Jupyter Notebook**
