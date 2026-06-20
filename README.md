# Vehicle Claims Prediction with Machine Learning

A machine learning classification project for predicting vehicle insurance claim labels using data preprocessing, feature engineering, imbalance handling, model comparison, threshold tuning, and XGBoost.

This project was developed as part of the ReDI School Machine Learning & AI classification challenge. The goal was to predict missing labels for vehicle insurance claim records using a complete machine learning workflow, from raw data cleaning to final prediction generation.

Because the target classes were highly imbalanced, the main evaluation metric was **Macro F1 Score**, which gives equal importance to both classes.

---

## Project Overview

Vehicle insurance claim datasets can be difficult to model because they often contain messy real-world information, missing values, inconsistent categories, outliers, and imbalanced target labels.

In this project, I built a classification pipeline to predict whether each vehicle claim belongs to `Label 0` or `Label 1`.

The work includes:

- Exploratory data analysis
- Data cleaning
- Missing value handling
- Outlier detection and soft clipping
- Feature engineering
- Categorical encoding
- Numerical scaling
- Imbalanced classification strategies
- Model comparison
- Threshold tuning
- Cross-validation
- Final prediction file generation

The best-performing model was a threshold-tuned **XGBoost classifier**, which achieved a validation **Macro F1 Score of 0.8126**.

---

## Problem Type

This is a **binary classification** task.

The target column is:

```text
Label
