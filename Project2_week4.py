import pandas as pd

# Customer_ID,Account_Age_Days,Monthly_Spend,Support_Calls,Inactivity_Days,Churn
# C101,120,45.5,4,35,Yes
# C102,450,120.0,0,5,No
# C103,90,25.0,5,40,Yes
# C104,300,85.0,1,12,No
# C105,210,60.0,2,20,No
# C106,60,15.0,6,45,Yes
# C107,500,200.0,1,8,No
# TASK 1 — Create the DatasetCreate the above dataset using Pandas.
data={
    "Customer_ID":["C101","C102","C103","C104","C105","C106","C107"],
    "Account_Age_Days":[120,450,90,300,210,60,500],
    "Monthly_Spend":[45.5,120.0,25.0,85.0,60.0,15.0,200.0],
    "Support_Calls":[4,0,5,1,2,6,1],
    "Inactivity_Days":[35,5,40,12,20,45,8],
    "Churn":["Yes","No","Yes","No","No","Yes","No"]
}
df=pd.DataFrame(data)
df

# TASK 2 — Display Dataset Information
print("No of Rows:",df.shape[0])
print("No of Columns:",df.shape[1])
print("\nColumns:")
for col in df.columns:
  print(col)

# TASK 3 — Identify Features and Target
features=["Account_Age_Days","Monthly_Spend","Support_Calls","Inactivity_Days"]
target="Churn"
print("Features:")
for feature in features:
  print(feature)
print("\nTarget:")
print(target)

# TASK 4 — Count Churned and Retained Customers
# -----------------------------------------------------------------------------------------------
# Calculate the count of churned vs. retained customers.
churn_counts=df["Churn"].value_counts()
print("Churn Status counts:")
print("No    ",churn_counts["No"])
print("Yes   ",churn_counts["Yes"])

# TASK 5 — Calculate Average Inactivity Days
# Calculate average inactivity days for churned vs. active customers.
print("Average Inactivity Days:")
churned=df[df["Churn"]=="Yes"][ "Inactivity_Days"].mean()
retained=df[df["Churn"]=="No"][ "Inactivity_Days"].mean()
print("Churned Customers  :",churned," days")
print("Retained Customers :",retained," days")

# TASK 6 — Apply a Rule-Based Prediction
# Apply company rule:
# IF Inactivity_Days > 30 AND Monthly_Spend < 50 THEN Churn = Yes ELSE No
def predict_churn(cust):
  if cust["Inactivity_Days"]>30 and cust["Monthly_Spend"]<50:
    return "Yes"
  else:
    return "No"
df["Prediction"] = df.apply(predict_churn, axis=1)
print(df[["Customer_ID","Churn","Prediction"]].rename(columns={"Churn":"Actual"}))

# TASK 7 — Calculate Rule Accuracy
# Compare predictions against actual outcomes.
correct_count=(df["Churn"]==df["Prediction"]).sum()
total_count=len(df)
accuracy=(correct_count/total_count)*100
print("Correct Predictions : ",correct_count)
print("Total Predictions   :",total_count)
print("Rule Based Accuracy:",f"{accuracy:.0f}%")

# TASK 8 — Test New Customer Scenarios
# Evaluate two new customers with the current rule:
# Customer A: Inactivity_Days = 32, Monthly_Spend = 150.0, Support_Calls = 6
# Customer B: Inactivity_Days = 28, Monthly_Spend = 30.0, Support_Calls = 8
customer_A = {
    "Inactivity_Days": 32,
    "Monthly_Spend": 150.0,
    "Support_Calls": 6
}
customer_B = {
    "Inactivity_Days": 28,
    "Monthly_Spend": 30.0,
    "Support_Calls": 8
}
print("Customer A Prediction :",predict_churn(customer_A))
print("Customer A Prediction :",predict_churn(customer_B))

# TASK 9 — Identify Features & Labels in Real-World Context
# Display the foundational definitions of Data, Features, and Target Labels.
print("FEATURES & LABELS FOUNDATIONS")

print("\nFeatures (X) : Input measures provided to the model (e.g., Inactivity_Days, Support_Calls).")
print("\nTarget (y)   : The ground-truth answer the model tries to learn/predict (e.g., Churn)")

# FINAL EXPECTED OUTPUT
# ---------------------
print("========== CUSTOMER CHURN ANALYSIS ==========")

print("\nTotal Customers        :",len(df))
print("\nChurned Customers      :",churn_counts["Yes"])
print("\nRetained Customers     :",churn_counts["No"])

print("Average Inactivity:\n")
print("Churned                :",churned)
print("Retained               :",retained)

print("\nRule-Based Accuracy    :",f"{accuracy:.0f}%")

print("\nNew Customer A Pred    :",predict_churn(customer_A))
print("New Customer B Pred    :",predict_churn(customer_B))

print("\nConclusion:")
print("Hardcoded rules fail when missing complex interactions (like high support calls).")
print("ML models dynamically balance all input features simultaneously.")
