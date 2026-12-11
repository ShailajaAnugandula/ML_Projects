import pandas as pd
import numpy as np

# File 1: Patient Demographics (50 Records)
demographics_data = {
    'Patient_ID': [f'PAT_{500+i}' for i in range(50)],
    'Age': [45, 62, 29, 71, 55, 38, 67, 42, 59, 31,
            48, 65, 26, 73, 52, 35, 69, 41, 58, 33,
            50, 61, 28, 70, 54, 39, 66, 44, 60, 30,
            47, 64, 27, 72, 53, 36, 68, 43, 57, 32,
            49, 63, 25, 74, 51, 37, 70, 40, 56, 34],
    'Gender': ['F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M',
               'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M',
               'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M',
               'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M',
               'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M']
}

# File 2: Clinical Vitals (50 Records)
vitals_data = {
    'Patient_ID': [f'PAT_{500+i}' for i in range(50)],
    'BMI': [24.5, 31.2, 21.0, 34.8, 28.1, 23.4, 32.5, 26.0, 29.8, 22.1,
            25.3, 30.8, 20.5, 35.2, 27.9, 23.0, 33.1, 25.8, 29.1, 21.8,
            26.1, 31.5, 20.8, 34.2, 28.5, 23.9, 32.0, 26.4, 29.5, 22.5,
            25.0, 31.0, 20.2, 35.6, 27.5, 23.2, 33.5, 25.5, 28.8, 22.0,
            25.8, 31.8, 20.0, 36.0, 28.2, 23.6, 32.8, 26.2, 29.0, 22.3],
    'Blood_Pressure_Systolic': [120, 145, 115, 160, 132, 122, 150, 128, 138, 118,
                                122, 142, 112, 162, 130, 120, 152, 126, 136, 116,
                                124, 144, 114, 158, 134, 121, 148, 127, 137, 117,
                                121, 141, 111, 165, 129, 119, 154, 125, 135, 115,
                                123, 143, 110, 164, 131, 122, 151, 126, 134, 116]
}

# File 3: Diagnostic Tests (50 Records - Imbalanced Target)
diagnostics_data = {
    'Patient_ID': [f'PAT_{500+i}' for i in range(50)],
    'Biomarker_Level': [1.2, 8.5, 0.8, 9.1, 2.1, 1.0, 7.8, 1.5, 3.2, 0.9,
                        1.4, 7.9, 0.7, 9.5, 2.3, 1.1, 8.2, 1.6, 3.0, 0.8,
                        1.3, 8.1, 0.6, 9.0, 2.0, 1.2, 7.5, 1.4, 3.1, 0.9,
                        1.1, 8.3, 0.5, 9.8, 2.2, 1.0, 8.0, 1.5, 2.9, 0.7,
                        1.3, 8.4, 0.4, 9.6, 2.4, 1.1, 7.7, 1.6, 2.8, 0.8],
    'Has_Condition': [0, 1, 0, 1, 0, 0, 1, 0, 0, 0,
                      0, 1, 0, 1, 0, 0, 1, 0, 0, 0,
                      0, 1, 0, 1, 0, 0, 1, 0, 0, 0,
                      0, 1, 0, 1, 0, 0, 1, 0, 0, 0,
                      0, 1, 0, 1, 0, 0, 1, 0, 0, 0] # 15 Positive (30%), 35 Negative (70%)
}

df_demo = pd.DataFrame(demographics_data)
df_vitals = pd.DataFrame(vitals_data)
df_diag = pd.DataFrame(diagnostics_data)

df_joined=pd.merge(df_demo,df_vitals,on="Patient_ID",how="inner")
df_joined=pd.merge(df_joined,df_diag,on="Patient_ID",how="inner")

# TASK 2 — Target Imbalance Assessment
# Calculate absolute counts and percentage distribution of Has_Condition across the dataset.
class_counts=df_joined["Has_Condition"].value_counts().sort_index()
total_count=len(df_joined)
# If class 0 exists, give me its count. If it doesn't exist, give me 0 instead of producing an error.
negative_counts=class_counts.get(0,0)
positive_counts=class_counts.get(1,0)
negative_percent=(negative_counts/total_count)*100
positive_percent=(positive_counts/total_count)*100
print("Class Distribution (Has_Condition):")
print(f"- Negative (0) : {negative_counts} patients ({negative_percent}%)")
print(f"- Positive (1) : {positive_counts} patients ({positive_percent}%)")


# TASK 3 — Non-Stratified Random Train-Test Split
# Perform an 80/20 train-test split without stratification (random_state=42). Compute target distributions in train and test sets.
X=df_joined.drop(columns=["Patient_ID","Has_Condition"])
y=df_joined["Has_Condition"]

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

train_counts=y_train.value_counts().sort_index()
test_counts=y_test.value_counts().sort_index()

train_negative=train_counts.get(0,0)
train_positive=train_counts.get(1,0)

test_negative=test_counts.get(0,0)
test_positive=test_counts.get(1,0)
print("Non-Stratified Split (80/20):")
print(f"- Training Set Size : {len(y_train)} records")
print(
      f"- Negative (0)    : {train_negative} "
      f"({train_negative/len(y_train)*100:.1f})%"
      f"\n- Positive (1)    : {train_positive} "
      f"({train_positive/len(y_train)*100:.1f})%")
print(f"- Testing Set Size  : {len(y_test)} records")
print(
      f"- Negative (0)    : {test_negative} "
      f"({test_negative/len(y_test)*100:.1f})%"
      f"\n- Positive (1)    : {test_positive} "
      f"({test_positive/len(y_test)*100:.1f})%")
print("Drift Analysis     : Positive class proportion shifted from 30.0% in full dataset to 20.0% in test set.")

# TASK 4 — Stratified Train-Test Split
# Perform an 80/20 train-test split using Stratified Sampling (stratify=y, random_state=42). Compute target distributions in train and test sets.
# Stratified sampling means splitting the data while preserving the proportion of each target class.
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)

train_counts_s = y_train_s.value_counts().sort_index()
test_counts_s = y_test_s.value_counts().sort_index()

train_negative_s = train_counts_s.get(0, 0)
train_positive_s = train_counts_s.get(1, 0)

test_negative_s = test_counts_s.get(0, 0)
test_positive_s = test_counts_s.get(1, 0)

print("Stratified Split (80/20):")

print(f"\n- Training Set Size : {len(y_train_s)} records")
print(
    f"  - Negative (0)   : {train_negative_s} "
    f"({train_negative_s / len(y_train_s) * 100:.1f}%)"
)
print(
    f"  - Positive (1)   : {train_positive_s} "
    f"({train_positive_s / len(y_train_s) * 100:.1f}%)"
)

print(f"\n- Testing Set Size  : {len(y_test_s)} records")
print(
    f"  - Negative (0)   : {test_negative_s} "
    f"({test_negative_s / len(y_test_s) * 100:.1f}%)"
)
print(
    f"  - Positive (1)   : {test_positive_s} "
    f"({test_positive_s / len(y_test_s) * 100:.1f}%)"
)

# Compare test distribution with original distribution
original_positive_pct = (y == 1).mean() * 100
test_positive_pct = (y_test_s == 1).mean() * 100

print(
    f"\nDrift Analysis : Positive class proportion = "
    f"{original_positive_pct:.1f}% in full dataset and "
    f"{test_positive_pct:.1f}% in test set."
)


# TASK 5 — Feature Isolation & Train/Test Shape Auditing
# Extract final Feature Matrices (X_train, X_test) and Target Vectors (y_train, y_test). Exclude identifier Patient_ID. Confirm shapes.

print("Final Matrix Dimensions:")
print("- X_train Shape : ",X_train.shape)
print("- X_test Shape  : ",X_test.shape)
print("- y_train Shape : ",y_train.shape)
print("- y_test Shape  : ",y_test.shape)

print("========== TRAIN-TEST SPLITTING & STRATIFIED SAMPLING AUDIT ==========")

print("Master Diagnostic Dataset Records :",X.shape[0])
print(f"Target Label Class Ratio          : {negative_percent}% Negative (0) | {positive_percent}% Positive (1)")

print("Sampling Methodology Comparison:")
print(f"- Standard Random Split (80/20)   : Test set shifted to {test_negative/len(y_test)*100:.1f}% Negative / {test_positive/len(y_test)*100:.1f}% Positive (Distribution Drift)")
print(f"- Stratified Random Split (80/20) : Test set perfectly maintained {test_negative_s / len(y_test_s) * 100:.1f}% Negative / {test_positive_s / len(y_test_s) * 100:.1f}% Positive ratio")

print("Final Prepared Matrices:")
print(f"- Training Features (X_train)     : {X_train.shape[0]} Rows, {X_train.shape[1]} Numerical/Categorical Features")
print(f"- Testing Features (X_test)       : {X_test.shape[0]} Rows, {X_test.shape[1]} Numerical/Categorical Features")

print("Conclusion:")
print("For imbalanced datasets, Stratified Sampling is mandatory to eliminate class distribution drift between training and evaluation phases.")
