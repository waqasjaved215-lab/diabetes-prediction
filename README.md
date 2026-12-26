# Diabetes Prediction

A machine learning project that predicts whether a patient has diabetes from diagnostic measurements (glucose, BMI, age and more), using the Pima Indians Diabetes dataset.

> For learning purposes only. This is not a medical diagnostic tool.

## Dataset

`diabetes.csv`: 768 patients, 8 numeric features and a binary `Outcome`. 500 patients (65.1%) have no diabetes and 268 (34.9%) do.

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). Place `diabetes.csv` in the same folder as the script.

## Approach

1. **Hidden missing values**: columns such as Insulin (374 zeros) and SkinThickness (227 zeros) contain `0` where a real measurement is impossible. These zeros were treated as missing values
2. **Split first, preprocess second**: 80% training / 20% test, stratified (`random_state=1`)
3. **Imputation**: missing values filled with the median of the training set only, to avoid data leakage
4. **Scaling**: `StandardScaler` for Logistic Regression
5. **Models**: Logistic Regression, Random Forest (`max_depth=5`) and Logistic Regression with `class_weight="balanced"`

## Results (test set: 154 patients)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 76.0% | 74.3% | 48.1% |
| Random Forest | 72.7% | 65.8% | 46.3% |
| Logistic Regression (balanced) | 75.3% | 64.3% | 66.7% |

Confusion matrix of the balanced Logistic Regression:

| | Predicted: no diabetes | Predicted: diabetes |
|---|---|---|
| **Actual: no diabetes** | 80 | 20 |
| **Actual: diabetes** | 18 | 36 |

## Insights

- Glucose, BMI and Age are the most important features
- The first two models missed more than half of the patients with diabetes (recall below 50%) even though accuracy looked acceptable
- Balancing the class weights raised recall from 48.1% to 66.7% while accuracy stayed about the same, at the cost of more false alarms (lower precision). In a screening scenario, missing a patient is usually costlier than a false alarm
- Results come from a single split of a small test set, so they may vary with a different split

## Possible improvements

- Use cross-validation and tune hyperparameters
- Adjust the decision threshold to trade precision for recall
- Try other imputation strategies and gradient boosting models

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib

## How to run

```
pip install pandas numpy scikit-learn matplotlib
python diabetes_prediction.py
```

The script prints the results and saves two plots: `glucose_by_outcome.png` and `feature_importance.png`.
