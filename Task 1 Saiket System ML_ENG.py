# ==========================================================
# Project: Customer Churn Analysis
# Task 1: Data Preparation
# Author: Pratik Chougale
# ==========================================================

# -------------------------
# 1. Import Libraries
# -------------------------
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)

print("Step 1: Libraries Imported Successfully.\n")


# -------------------------
# 2. Load Dataset
# -------------------------
file_path = r"D:\AI ML Study\Telco_Customer_Churn_Dataset  (1).csv"
try:
    df = pd.read_csv(file_path)
    print("Step 2: Dataset Loaded Successfully.")
except FileNotFoundError:
    print("ERROR: CSV file not found. Please check file path.")
    exit()

print("Initial Dataset Shape:", df.shape, "\n")


# -------------------------
# 3. Basic Dataset Info
# -------------------------
print("Dataset Information:\n")
df.info()

print("\nMissing Values Before Cleaning:\n")
print(df.isnull().sum())


# -------------------------
# 4. Data Cleaning
# -------------------------

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove rows with missing TotalCharges
df.dropna(inplace=True)

print("\nAfter Cleaning Missing Values:")
print("New Dataset Shape:", df.shape)


# Remove customerID (not useful for ML model)
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

print("Removed 'customerID' column.")


# -------------------------
# 5. Encode Target Variable
# -------------------------
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("\nTarget Variable Encoded Successfully.")
print(df["Churn"].value_counts())


# -------------------------
# 6. Encode Categorical Variables
# -------------------------
df = pd.get_dummies(df, drop_first=True)

print("\nCategorical Variables Encoded Successfully.")
print("Dataset Shape After Encoding:", df.shape)


# -------------------------
# 7. Final Check
# -------------------------
print("\nFinal Missing Values Count:", df.isnull().sum().sum())

print("\nFinal Data Types:")
print(df.dtypes)

print("\n✅ TASK 1 COMPLETED SUCCESSFULLY!")


# Task 2: Train-Test Split
# Author: Pratik Uttam Chougale
# ============================================================

# =========================
# STEP 1: Import Libraries
# =========================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

print("Step 1: Libraries Imported Successfully.\n")

# =========================
# STEP 2: Load Dataset
# =========================
file_path =r"D:\AI ML Study\Telco_Customer_Churn_Dataset  (1).csv" 

try:
    df = pd.read_csv(file_path)
    print("Step 2: Dataset Loaded Successfully.\n")
except FileNotFoundError:
    print("ERROR: CSV file not found. Please check file name or path.")
    exit()

# =========================
# STEP 3: Basic Information
# =========================
print("Dataset Shape Before Cleaning:", df.shape)
print("\nMissing Values Before Cleaning:\n")
print(df.isnull().sum())

# =========================
# TASK 1: DATA PREPARATION
# =========================

print("\n============================================")
print("TASK 1: DATA PREPARATION STARTED")
print("============================================")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove missing values
df.dropna(inplace=True)

print("\nShape After Removing Missing Values:", df.shape)

# Remove customerID column
df.drop("customerID", axis=1, inplace=True)
print("Removed 'customerID' column.")

# Encode Target Variable (Churn)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
print("Target Variable Encoded Successfully.")

# One-Hot Encoding for categorical variables
df = pd.get_dummies(df, drop_first=True)
print("Categorical Variables Encoded Successfully.")

print("\nFinal Dataset Shape After Encoding:", df.shape)

print("\nFinal Missing Values:\n")
print(df.isnull().sum().sum())

print("\n✅ TASK 1 COMPLETED SUCCESSFULLY!\n")

# =========================
# TASK 2: TRAIN-TEST SPLIT
# =========================

print("============================================")
print("TASK 2: TRAIN-TEST SPLITTING STARTED")
print("============================================")

# Separate Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

print("Features and Target Variable Separated Successfully.")

# Perform Train-Test Split (80% - 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData Split Successfully!")

# Display Shapes
print("\nTraining Set Shape:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting Set Shape:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Check distribution
print("\nChurn Distribution in Training Set:")
print(y_train.value_counts(normalize=True))

print("\nChurn Distribution in Testing Set:")
print(y_test.value_counts(normalize=True))

print("\n✅ TASK 2 COMPLETED SUCCESSFULLY!")
print("\n============================================")
print("ALL TASKS COMPLETED SUCCESSFULLY 🎯")
print("============================================")


# ============================================
# TASK 3: FEATURE SELECTION
# ============================================

print("\n============================================")
print("TASK 3: FEATURE SELECTION STARTED")
print("============================================")

# Calculate Correlation Matrix
correlation_matrix = df.corr()

# Correlation with Target Variable (Churn)
churn_correlation = correlation_matrix["Churn"].sort_values(ascending=False)

print("\nTop Features Positively Correlated with Churn:\n")
print(churn_correlation.head(10))

print("\nTop Features Negatively Correlated with Churn:\n")
print(churn_correlation.tail(10))

# Selecting Top Important Features (excluding Churn itself)
important_features = churn_correlation[1:11].index.tolist()

print("\nSelected Important Features for Model Training:\n")
for feature in important_features:
    print(feature)

# Creating New Feature Set
X_selected = df[important_features]
y_selected = df["Churn"]

print("\nShape of Selected Feature Dataset:", X_selected.shape)

print("\n✅ TASK 3 COMPLETED SUCCESSFULLY!")



# ============================================
# TASK 4: MODEL SELECTION
# ============================================

print("\n============================================")
print("TASK 4: MODEL SELECTION STARTED")
print("============================================")

from sklearn.linear_model import LogisticRegression

# Initialize Model
model = LogisticRegression(max_iter=1000)

print("\nModel Selected: Logistic Regression")

print("\nReason for Selection:")
print("• Suitable for Binary Classification")
print("• Efficient for structured datasets")
print("• Provides interpretable coefficients")

print("\nModel Configuration:")
print(model)

print("\n✅ TASK 4 COMPLETED SUCCESSFULLY!")


# ============================================
# TASK 5: MODEL TRAINING
# ============================================

print("\n============================================")
print("TASK 5: MODEL TRAINING STARTED")
print("============================================")

# Use Selected Features for Training
from sklearn.linear_model import LogisticRegression

# Initialize Model
model = LogisticRegression(max_iter=1000)

# Split Selected Features (Important Step)
from sklearn.model_selection import train_test_split

X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(
    X_selected,
    y_selected,
    test_size=0.20,
    random_state=42,
    stratify=y_selected
)

# Train Model
model.fit(X_train_sel, y_train_sel)

print("\nModel Training Completed Successfully!")

# Check Model Coefficients
coefficients = pd.Series(model.coef_[0], index=X_selected.columns)
print("\nFeature Importance (Model Coefficients):\n")
print(coefficients.sort_values(ascending=False))

print("\nModel Intercept:", model.intercept_[0])

print("\n✅ TASK 5 COMPLETED SUCCESSFULLY!")


# ============================================
# TASK 6: MODEL EVALUATION
# ============================================

print("\n============================================")
print("TASK 6: MODEL EVALUATION STARTED")
print("============================================")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Make Predictions on Test Data
y_pred = model.predict(X_test_sel)
y_prob = model.predict_proba(X_test_sel)[:, 1]

# Calculate Metrics
accuracy = accuracy_score(y_test_sel, y_pred)
precision = precision_score(y_test_sel, y_pred)
recall = recall_score(y_test_sel, y_pred)
f1 = f1_score(y_test_sel, y_pred)
roc_auc = roc_auc_score(y_test_sel, y_prob)

# Print Results
print("\nModel Performance Metrics:")
print("-----------------------------------")
print(f"Accuracy     : {accuracy:.4f}")
print(f"Precision    : {precision:.4f}")
print(f"Recall       : {recall:.4f}")
print(f"F1 Score     : {f1:.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_sel, y_pred))

print("\nClassification Report:")
print(classification_report(y_test_sel, y_pred))

print("\n✅ TASK 6 COMPLETED SUCCESSFULLY!")
print("\n🎯 ALL 6 TASKS COMPLETED SUCCESSFULLY 🎯")