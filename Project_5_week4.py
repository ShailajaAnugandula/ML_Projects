import  pandas as pd
import numpy as np

data={
    "Patient_ID":["P_501","P_502","P_503","P_504","P_505","P_506","P_507","P_508","P_509","P_510"],
    "Heart_Rate_BPM":[72,125,95,68,140,88,75,130,92,70],
     "Systolic_BP":[120,165,138,115,180,130,122,170,135,118],
     "Oxygen_Sat_Pct":[98,89,94,99,85,95,97,88,93,98],
     "Age":[35,68,45,28,75,52,40,62,50,30],
    "Triage_Category":["General","ICU","Urgent","General","ICU","Urgent","General","ICU","Urgent","General"]
}


# TASK 1 — Dataset Construction: Load the 10 patient records into a Pandas DataFrame.
df=pd.DataFrame(data)
df

# TASK 2 — Supervised Paradigm Identification: Identify whether this is Classification or Regression. State whether the target is discrete or continuous.
print("\nSupervised Paradigm:")
print("Multi-Class Classification")

print("\nTarget Type:")
print("Discrete Categorical Target")

print("\nTarget Column:")
print("Triage_Category")

# TASK 3 — Input-Output Splitting: Extract feature matrix $X$ and target vector $y$. Exclude non-predictive Patient_ID.
X=df.drop(columns=["Patient_ID","Triage_Category"])
y=df["Triage_Category"]
print("Features(X): ",X.columns.tolist())
print("Target: ",y.name)
print("X shape: ",X.shape)
print("Y shape: ",y.shape)


# TASK 4 — Multi-Class Target Distribution: Calculate absolute counts and percentages for General, Urgent, and ICU.
class_counts=y.value_counts()
class_percent=y.value_counts(normalize=True)*100
print("Class counts: ",class_counts)
print("Class Percentage: ",class_percent)
for category in ["General","Urgent","ICU"]:
  count=class_counts[category]
  percent=class_percent[category]
  print(f"{category}   :" f"{count} ({percent:.1f}%)")

# TASK 5 — Group-Wise Feature Means: Compute mean Heart_Rate_BPM, Systolic_BP, and Oxygen_Sat_Pct for each triage level.
group_mean=df.groupby("Triage_Category")[["Heart_Rate_BPM", "Systolic_BP", "Oxygen_Sat_Pct"]].mean()
print(round(group_mean,2))

# TASK 6 — Supervised Algorithm Selection Guide: Map candidate algorithms (Logistic Regression, Decision Trees, K-Nearest Neighbors) to this task with justifications.
print("\nAlgorithm Guidance:")
print("\n1. Logistic Regression")
print(
    "   Suitable for multi-class classification and provides "
    "interpretable class probabilities."
)

print("\n2. Decision Tree")
print(
    "   Suitable for classification and can learn "
    "interpretable feature-based decision boundaries."
)

print("\n3. K-Nearest Neighbors (KNN)")
print(
    "   Suitable for multi-class classification by comparing "
    "a new patient with similar patients in the training data."
)

print(
    "\nRecommendation: Decision Trees or Multi-Class Logistic "
    "Regression are recommended for interpretable clinical "
    "rule boundaries."
)

print("========== EMERGENCY PATIENT TRIAGE ANALYSIS ==========")
print("Dataset Shape              : ",df.shape[0]," Rows",df.shape[1]," Columns")
print("Supervised Paradigm        : Multi-Class Classification (Discrete Categorical Target)")

print("Features (X)               : ",X.columns.tolist())
print("Target (y)                 : ",y.name)

print("Class Distribution:\n")
for category in ["General","Urgent","ICU"]:
  count=class_counts[category]
  percent=class_percent[category]
  print(f"{category}   :" f"{count} ({percent:.1f}%)")

print("Triage Level Group Averages:\n")
print(print(round(group_mean,2)))

print("Algorithm Guidance: Decision Trees or Multi-Class Logistic Regression are recommended for interpretable clinical rule boundaries.")
