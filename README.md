# Vehicle Claims Prediction with Machine Learning

A machine learning classification project for predicting vehicle insurance claim labels using data preprocessing, feature engineering, imbalance handling, model comparison, threshold tuning, and XGBoost.

This project was developed as part of the ReDI School Machine Learning & AI classification challenge. The goal of the challenge was to predict the missing labels for vehicle insurance claim records and prepare a final prediction file in the required format.

---

## Project Overview

Vehicle insurance claim data can be challenging because it may include missing values, inconsistent categories, outliers, and imbalanced target classes.

In this project, I built a complete machine learning workflow to classify vehicle claim records into two possible labels:

```text
0 or 1
```

The workflow includes:

* Data loading
* Data cleaning
* Missing value handling
* Outlier checking
* Feature engineering
* Categorical encoding
* Numerical scaling
* Handling class imbalance
* Training different machine learning models
* Comparing model performance
* Threshold tuning
* Cross-validation
* Final prediction generation

The best-performing model was a threshold-tuned XGBoost classifier.

---

## Problem Type

This is a binary classification problem.

The target column is:

```text
Label
```

The model predicts whether each vehicle claim belongs to:

```text
Label 0
```

or:

```text
Label 1
```

---

## Dataset Files

The project uses three main files:

| File                      | Description                                    |
| ------------------------- | ---------------------------------------------- |
| `labeled_data.xlsx`       | Training data with known labels                |
| `unlabeled_data.xlsx`     | Data without labels, used for final prediction |
| `example_prediction.xlsx` | Example format for the final prediction file   |

The final prediction file should have the same structure as the example file:

```text
ID, Label
```

---

## Dataset Shape

| Dataset               |   Rows | Columns |
| --------------------- | -----: | ------: |
| Labeled data          | 37,636 |      26 |
| Unlabeled data        | 16,130 |      25 |
| Final prediction file | 16,130 |       2 |

---

## Main Features

The dataset contains information about vehicles, advertisements, repairs, and claim-related details.

Examples of original features include:

```text
Maker
Genmodel
Genmodel_ID
Color
Reg_year
Bodytype
Runned_Miles
Engin_size
Gearbox
Fuel_type
Seat_num
Door_num
Adv_year
Adv_month
Adv_day
Price
issue
issue_id
breakdown_date
repair_date
repair_complexity
repair_cost
repair_hours
value
Label
```

---

## Class Imbalance

The labeled dataset was highly imbalanced.

| Label |  Count | Percentage |
| ----- | -----: | ---------: |
| 0     | 33,501 |      89.0% |
| 1     |  4,135 |      11.0% |

Because of this imbalance, accuracy alone was not enough to evaluate the model.

A model could predict the majority class very well and still perform poorly on the minority class. For this reason, Macro F1 Score was used as the main evaluation metric.

---

## Evaluation Metric

The main evaluation metric was:

```python
from sklearn.metrics import f1_score

score = f1_score(y_true, y_pred, average="macro")
```

Macro F1 calculates the F1 score for each class separately and then takes the average.

This is useful for imbalanced datasets because it gives equal importance to both classes.

---

## Data Preprocessing

The preprocessing steps included:

* Cleaning and standardizing column names
* Checking missing values
* Handling missing numerical values
* Handling missing categorical values
* Converting date columns to datetime format
* Cleaning inconsistent category values
* Converting engine size into a usable numerical format
* Checking impossible or suspicious values
* Creating flags for unusual values
* Applying soft outlier clipping
* Scaling numerical features
* Encoding categorical features

These steps helped make the dataset more suitable for machine learning models.

---

## Feature Engineering

Several new features were created to improve model performance and capture more meaningful relationships in the data.

Examples of engineered features:

```text
vehicle_age
repair_delay_days
breakdown_month
repair_month
miles_per_year
repair_cost_to_price
price_value_diff
price_to_value_ratio
repair_cost_per_hour
mileage_price_ratio
old_car_flag
negative_vehicle_age_flag
negative_miles_flag
negative_repair_cost_flag
high_repair_hours_flag
high_seat_num_flag
zero_door_num_flag
engine_size_outlier_flag
```

These features were designed to capture relationships between vehicle age, mileage, price, repair cost, repair duration, and claim behavior.

---

## Models Tested

Several machine learning models and imbalance-handling strategies were tested:

* Logistic Regression with balanced class weights
* Logistic Regression with threshold tuning
* Logistic Regression with SMOTE
* Logistic Regression with ADASYN
* Logistic Regression with KMeansSMOTE
* Random Forest with balanced class weights
* Random Forest with threshold tuning
* Random Forest with SMOTE
* Random Forest with ADASYN
* Random Forest with KMeansSMOTE
* XGBoost with class imbalance weighting
* XGBoost with threshold tuning

---

## Model Comparison

| Model                               | Validation Macro F1 |
| ----------------------------------- | ------------------: |
| XGBoost threshold tuned             |              0.8126 |
| XGBoost balanced                    |              0.8110 |
| Random Forest threshold tuned       |              0.8101 |
| Logistic Regression threshold tuned |              0.7762 |
| Logistic Regression SMOTE           |              0.7760 |
| Logistic Regression balanced        |              0.7721 |
| Logistic Regression ADASYN          |              0.7685 |
| Random Forest SMOTE                 |              0.7503 |
| Random Forest ADASYN                |              0.7475 |
| Logistic Regression KMeansSMOTE     |              0.7420 |
| Random Forest KMeansSMOTE           |              0.6846 |
| Random Forest balanced              |              0.6557 |

---

## Best Model

The best-performing approach was:

```text
XGBoost with class imbalance weighting and threshold tuning
```

The final selected model used:

```python
XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=imbalance_ratio,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)
```

Best validation threshold:

```text
0.56
```

Best validation Macro F1 Score:

```text
0.8126
```

---

## Cross-Validation

Cross-validation was used to check that the model performance was stable and not only dependent on one train-validation split.

XGBoost 3-fold cross-validation result:

| Model            | CV Macro F1 Mean | CV Macro F1 Standard Deviation |
| ---------------- | ---------------: | -----------------------------: |
| XGBoost balanced |           0.8087 |                         0.0040 |

The low standard deviation shows that the model performance was relatively stable across different folds.

---

## Final Prediction

After selecting the best model, the final model was trained and used to predict the labels for the unlabeled dataset.

The final prediction file was saved as:

```text
final_prediction.xlsx
```

The final file contains two columns:

```text
ID
Label
```

Final prediction shape:

```text
16,130 rows × 2 columns
```

Predicted label distribution:

| Label | Percentage |
| ----- | ---------: |
| 0     |      80.3% |
| 1     |      19.7% |

---

## Project Structure

Recommended repository structure:

```text
vehicle-claims-prediction-xgboost/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── notebooks/
│   └── ReDI_Competition_Dalileh_Oladzadeh.ipynb
│
├── outputs/
│   └── final_prediction.xlsx
│
└── docs/
    └── project_description.docx
```

If the dataset is allowed to be shared publicly, it can be placed inside a `data/` folder:

```text
data/
├── labeled_data.xlsx
├── unlabeled_data.xlsx
└── example_prediction.xlsx
```

If the dataset is not included in the repository, the user should place the required Excel files inside a local `data/` folder before running the notebook.

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/your-username/vehicle-claims-prediction-xgboost.git
cd vehicle-claims-prediction-xgboost
```

### 2. Install the required packages

```bash
pip install -r requirements.txt
```

### 3. Add the data files

Place the following files inside a local `data/` folder:

```text
labeled_data.xlsx
unlabeled_data.xlsx
example_prediction.xlsx
```

### 4. Run the notebook

Open and run the notebook:

```text
notebooks/ReDI_Competition_Dalileh_Oladzadeh.ipynb
```

The notebook will generate the final prediction file:

```text
final_prediction.xlsx
```

---

## Requirements

The main Python libraries used in this project are:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
openpyxl
```

A suggested `requirements.txt` file:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
openpyxl
```

---

## Key Learnings

This project helped me practice a full machine learning workflow on a realistic classification problem.

The most important lessons from this project were:

* Accuracy is not enough for imbalanced datasets
* Macro F1 is more suitable when both classes matter
* Feature engineering can improve model performance
* Threshold tuning can improve classification results
* Oversampling methods do not always outperform class weighting
* XGBoost works well for structured tabular data
* Cross-validation is useful for checking model stability

---

## Future Improvements

Possible future improvements include:

* More advanced hyperparameter tuning
* SHAP analysis for model explainability
* Comparison with LightGBM or CatBoost
* Deeper feature importance analysis
* A small Streamlit app for interactive prediction
* More business interpretation of false positives and false negatives

---

## Author

**Dalileh Oladzadeh AbbasAbadi**

Mathematics graduate with an interest in machine learning, data science, and applied AI.

This project was created as part of the ReDI School Machine Learning & AI course.

---

## License

This repository can be released under the MIT License for the code.

If the dataset belongs to a private or course-specific challenge, the raw data should only be shared if permission is granted by the challenge organizers.
