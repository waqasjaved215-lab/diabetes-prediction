"""
Diabetes Prediction (Pima Indians Diabetes dataset)

Predicts whether a patient has diabetes from diagnostic measurements.
For learning purposes only, not for real medical decisions.

Data: diabetes.csv (place it in the same folder as this script).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

DATA_PATH = "diabetes.csv"
RANDOM_STATE = 1

# 1. Load the data
df = pd.read_csv(DATA_PATH)
df = df.rename(columns={"DiabetesPedigreeFunction": "DiabetesPedigree"})
print(df.head())
print("\nShape (rows, columns):", df.shape)
print("\nOutcome (0 = no diabetes, 1 = diabetes):")
print(df["Outcome"].value_counts())

# 2. Exploratory analysis
print("\nFeature means by outcome:")
print(df.groupby("Outcome").mean().round(1))

df.groupby("Outcome")["Glucose"].mean().plot(kind="bar", title="Average glucose by outcome")
plt.ylabel("Glucose")
plt.tight_layout()
plt.savefig("glucose_by_outcome.png", dpi=120)
plt.show()

# 3. Hidden missing values
# Glucose, BloodPressure, SkinThickness, Insulin and BMI cannot be 0 in reality,
# so zeros in these columns are missing values
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nZeros in columns where 0 is impossible:")
print((df[zero_as_missing] == 0).sum())

df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)

# 4. Split first, then preprocess, to avoid data leakage
X = df.drop(columns=["Outcome"])
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 5. Impute missing values with the training-set median
medians = X_train.median()
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# 6. Scale features (needed for Logistic Regression, not for Random Forest)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Train three models
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)
log_pred = log_model.predict(X_test_scaled)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# Class weights make the model pay more attention to the minority (diabetes) class
balanced_model = LogisticRegression(max_iter=1000, class_weight="balanced")
balanced_model.fit(X_train_scaled, y_train)
balanced_pred = balanced_model.predict(X_test_scaled)


# 8. Evaluate
# In a medical setting recall matters: it shows how many real patients were found
def show_results(name, pred):
    print(f"\n{name}")
    print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
    print(f"Precision: {precision_score(y_test, pred):.3f}")
    print(f"Recall   : {recall_score(y_test, pred):.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))


show_results("Logistic Regression", log_pred)
show_results("Random Forest", rf_pred)
show_results("Logistic Regression (class_weight='balanced')", balanced_pred)

# 9. Feature importance (Random Forest)
importance = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance:")
print(importance.round(3))

importance.plot(kind="bar", title="Feature importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.show()

# 10. Predict for a new patient
new_patient = pd.DataFrame([{
    "Pregnancies": 2, "Glucose": 150, "BloodPressure": 80, "SkinThickness": 30,
    "Insulin": 120, "BMI": 33.5, "DiabetesPedigree": 0.6, "Age": 45,
}])[X.columns]

result = rf_model.predict(new_patient)[0]
probability = rf_model.predict_proba(new_patient)[0][1]
print("\nNew patient prediction:", "Diabetes" if result == 1 else "No diabetes")
print(f"Estimated probability of diabetes: {probability:.1%}")
