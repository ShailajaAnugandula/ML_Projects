import pandas as pd
import numpy as np

tx_data = {
    'Tx_ID': [f'TX_{1000+i}' for i in range(50)],
    'Account_ID': [f'ACC_{(i%10)+101}' for i in range(50)],
    'Terminal_ID': [f'TRM_{(i%8)+501}' for i in range(50)],
    'Tx_Amount': [15.2, 1250.0, 45.0, 3200.0, 8.5, 980.0, 2100.0, 12.0, 4500.0, 65.0, 1100.0, 25.0, 2800.0, 80.0, 1750.0, 5.0, 3900.0, 18.0, 1300.0, 95.0, 2400.0, 30.0, 4100.0, 40.0, 1600.0, 15.0, 3100.0, 55.0, 2200.0, 10.0, 1450.0, 70.0, 4800.0, 22.0, 1900.0, 12.0, 2600.0, 85.0, 3300.0, 35.0, 1200.0, 60.0, 4200.0, 18.0, 1800.0, 45.0, 2900.0, 25.0, 2100.0, 90.0],
    'Tx_Hour': [14, 2, 11, 3, 16, 1, 4, 18, 23, 10, 2, 15, 1, 12, 3, 19, 4, 13, 2, 9, 3, 17, 1, 11, 4, 20, 2, 8, 3, 15, 1, 14, 4, 18, 2, 12, 3, 10, 1, 16, 2, 11, 4, 21, 3, 9, 2, 13, 1, 7],
    'Is_Fraud': [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}


acc_data = {
    'Account_ID': [f'ACC_{i}' for i in range(101, 111)],
    'Avg_Monthly_Tx_Vol': [1200.0, 300.0, 1500.0, 400.0, 2000.0, 250.0, 500.0, 1800.0, 350.0, 1100.0],
    'Account_Age_Months': [48, 6, 60, 3, 84, 2, 12, 72, 4, 36]
}

trm_data = {
    'Terminal_ID': [f'TRM_{i}' for i in range(501, 509)],
    'Terminal_Risk_Score': [0.1, 0.8, 0.2, 0.9, 0.15, 0.75, 0.85, 0.05],
    'Is_Foreign_Location': [0, 1, 0, 1, 0, 1, 1, 0]
}

blk_data = {
    'Tx_ID': [f'TX_{1000+i}' for i in range(50)],
    'High_Risk_IP_Flag': [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

df_tx = pd.DataFrame(tx_data)
df_acc = pd.DataFrame(acc_data)
df_trm = pd.DataFrame(trm_data)
df_blk = pd.DataFrame(blk_data)

# TASK 1 — Enterprise 4-Table Relational Merge: Perform sequential inner/left joins
# on df_tx, df_acc, df_trm, and df_blk to build a single master fraud analytical table.
df_master=pd.merge(df_tx,df_acc,on="Account_ID",how="left")

df_master=pd.merge(df_master,df_trm,on="Terminal_ID",how="left")

df_master=pd.merge(df_master,df_blk,on="Tx_ID",how="left")

print(df_master.head(5))

# TASK 2 — Schema Validation: Output dataset dimensions, inspect column data types, and check missing value distributions.
print("Master Dataset Records     : ",df_master.shape[0])
print("Rows: ",df_master.shape[0])
print("Columns:", df_master.shape[1])
print("Datatypes: ",df_master.columns.dtype)
print("Missing values:")
print(df_master.isnull().sum())

# TASK 3 — Feature Space Definition: Classify inputs into predictive features versus operational identifiers (Tx_ID, Account_ID, Terminal_ID).
#  Explicitly specify binary target Is_Fraud.
y=df_master["Is_Fraud"]
X=df_master.drop(columns=["Is_Fraud","Tx_ID","Account_ID","Terminal_ID"])
op_id=df_master[["Tx_ID","Account_ID","Terminal_ID"]]
print("Target: ",y.name)
print("Target classes: ",sorted(y.unique().tolist()))
print("Predictive features: ",X.columns.tolist())
print("Operational identifiers: ",op_id.columns.tolist())

# TASK 4 — Fraud Class Aggregation: Compute class balances (0 vs. 1) and
# calculate median Tx_Amount and Terminal_Risk_Score per class.
print("Class balance: ",y.value_counts())
grouped_median=df_master.groupby("Is_Fraud")[["Tx_Amount","Terminal_Risk_Score"]].median()
print("Grouped Median: ",grouped_median)


# TASK 5 — Rule-Based Fraud System Simulation: Apply security rule: IF (Tx_Amount > 1000
# AND Tx_Hour IN [1,2,3,4]) OR High_Risk_IP_Flag == 1 THEN Prediction = 1 ELSE 0.
df_master["Rule_Prediction"]=np.where(
   (
     (df_master["Tx_Amount"]>1000) &
    (df_master["Tx_Hour"].isin([1,2,3,4]))
   )
   |
   (df_master["High_Risk_IP_Flag"]==1),
   1,0
)

print(df_master[[
    "Tx_ID",
    "Tx_Amount",
    "Tx_Hour",
    "High_Risk_IP_Flag",
    "Is_Fraud",
    "Rule_Prediction"
]].head(10))

# TASK 6 — Quantitative Fraud Detection Performance: Compute accuracy, correct detections, false alarms, and missed fraud occurrences.
correct_pred=(df_master["Rule_Prediction"]==df_master["Is_Fraud"]).sum()
total_pred=len(df_master)
accuracy=(correct_pred/total_pred)*100
false_alarms=(
    (df_master["Rule_Prediction"]==1) & (df_master["Is_Fraud"]==0)
).sum()
missed_alarms=(
    (df_master["Rule_Prediction"]==0) & (df_master["Is_Fraud"]==1)
).sum()
print(f"Accuracy: {accuracy:.2f}%")
print("Correct_Detections:",correct_pred)
print("False Alarms:",false_alarms)
print("Missed Alarms:",missed_alarms)

# TASK 7 — Train vs Predict Lifecycle Blueprint: Format 5 records representing live transaction stream (excluding target Is_Fraud).
# Explain how training phase differs from live prediction phase.
X_train = df_master.drop(
    columns=["Tx_ID", "Account_ID", "Terminal_ID", "Is_Fraud", "Rule_Prediction"]
)

y_train = df_master["Is_Fraud"]
live_transactions = df_master[
    [
        "Tx_ID",
        "Account_ID",
        "Terminal_ID",
        "Tx_Amount",
        "Tx_Hour",
        "Avg_Monthly_Tx_Vol",
        "Account_Age_Months",
        "Terminal_Risk_Score",
        "Is_Foreign_Location",
        "High_Risk_IP_Flag"
    ]
].head(5)

print("Live Transaction Stream:")
X_live = live_transactions.drop(
    columns=["Tx_ID", "Account_ID", "Terminal_ID"]
)
print(X_live)
print("\nTRAINING PHASE:")
print("X = Predictive features")
print("y = Is_Fraud (ground truth)")
print("The ML model learns patterns from historical transactions.")

print("\nLIVE PREDICTION PHASE:")
print("Input = New transaction features only (X)")
print("Is_Fraud is not available yet.")
print("The trained model predicts the fraud class or risk score.")

master_records = len(df_master)

# Predictive feature count
feature_count = df_master.drop(columns=["Tx_ID","Account_ID","Terminal_ID"]).shape[1]

# Class distribution
legitimate_count = (df_master["Is_Fraud"] == 0).sum()
fraud_count = (df_master["Is_Fraud"] == 1).sum()

legitimate_pct = (legitimate_count / master_records) * 100
fraud_pct = (fraud_count / master_records) * 100

# Group medians
group_medians = df_master.groupby("Is_Fraud")[
    ["Tx_Amount", "Terminal_Risk_Score"]
].median()

legit_tx_median = group_medians.loc[0, "Tx_Amount"]
fraud_tx_median = group_medians.loc[1, "Tx_Amount"]

legit_risk_median = group_medians.loc[0, "Terminal_Risk_Score"]
fraud_risk_median = group_medians.loc[1, "Terminal_Risk_Score"]

# Rule performance
correct_predictions = (
    df_master["Rule_Prediction"] == df_master["Is_Fraud"]
).sum()

accuracy = (correct_predictions / master_records) * 100

false_alarms = (
    (df_master["Rule_Prediction"] == 1) &
    (df_master["Is_Fraud"] == 0)
).sum()

missed_frauds = (
    (df_master["Rule_Prediction"] == 0) &
    (df_master["Is_Fraud"] == 1)
).sum()

print("========== FINANCIAL CREDIT CARD FRAUD AUDIT ==========")

print(f"\nMaster Dataset Records     : {master_records}")
print(f"Total Predictive Features  : {feature_count}")

print(
    f"\nClass Distribution (Fraud) : "
    f"Legitimate = {legitimate_count} ({legitimate_pct:.1f}%), "
    f"Fraudulent = {fraud_count} ({fraud_pct:.1f}%)"
)

print("\nGroup Medians:")
print(
    f"- Median Tx Amount         : "
    f"Fraud = ${fraud_tx_median:,.2f} | "
    f"Legitimate = ${legit_tx_median:,.2f}"
)

print(
    f"- Terminal Risk Score      : "
    f"Fraud = {fraud_risk_median:.2f} | "
    f"Legitimate = {legit_risk_median:.2f}"
)

print("\nStatic Security Rule Evaluation:")
print(f"- Rule Accuracy            : {accuracy:.2f}%")
print(f"- False Alarms (FP)        : {false_alarms}")
print(f"- Missed Frauds (FN)       : {missed_frauds}")

print("\nProduction Pipeline Note:")
print(
    "During training, both feature matrix X and ground-truth y "
    "are passed to fit parameters. In live production inference, "
    "only transaction streams (X) are provided to output risk "
    "scores."
)



