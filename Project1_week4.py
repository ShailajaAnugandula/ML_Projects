import pandas as pd

# TASK 1 — Create the Dataset
# Employee_ID,Distance_KM,Travel_Time_Min,Previous_Late_Count,Weather,Transport,Late
# E101,5,20,1,Clear,Bus,No
# E102,18,65,5,Rain,Bus,Yes
# E103,7,30,0,Clear,Car,No
# E104,22,75,7,Rain,Bus,Yes
# E105,10,40,2,Cloudy,Bike,No
data={
    "Employee_ID":["E101","E102","E103","E104","E105"],
    "Distance_KM":[5,18,7,22,10],
    "Travel_Time_Min":[20,65,30,75,40],
    "Previous_Late_Count":[1,5,0,7,2],
    "Weather":["Clear","Rain","Clear","Rain","Cloudy"],
    "Transport":["Bus","Bus","Car","Bus","Bike"],
    "Late":["No","Yes","No","Yes","No"]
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
features=["Distance_KM","Travel_Time_Min","Previous_Late_Count","Weather","Transport"]
target="Late"
print("\nFeatures:")
for feature in features:
  print(feature)
print("\nTarget:")
print(target)

# TASK 4 — Count Late and Non-Late Employees
late_counts=df["Late"].value_counts()

print("Late Employees  :",late_counts["Yes"])
print("Not Late Employees:",late_counts["No"])

# TASK 5 — Calculate Average Travel Time
print("Average Travel Time\n")
late=df[df["Late"]=="Yes"][ "Travel_Time_Min"].mean()
not_late=df[df["Late"]=="No"][ "Travel_Time_Min"].mean()
print("Late Employees:\n",late," minutes")
print("Not Late Employees:\n",not_late," minutes")

# TASK 6 — Apply a Rule-Based Prediction
df["Prediction"]=(
    (df["Distance_KM"]>15) &
     (df["Travel_Time_Min"]>60)
).map({True:"Yes",False:"No"})

print(df[["Employee_ID","Late","Prediction"]].rename(columns={"Late":"Actual"}))

# TASK 7 — Calculate Rule Accuracy
correct_count=(df["Late"]==df["Prediction"]).sum()
total_count=len(df)
accuracy=(correct_count/total_count)*100
print("Correct Predictions : ",correct_count)
print("Total Predictions   :",total_count)
print("Rule Based Accuracy:",accuracy,"%")


# TASK 8 — Predict for a New Employee
new_employee={
"Distance_KM": 20,
"Travel_Time_Min":70,
"Previous_Late_Count" : 3,
"Weather":"Rain",
"Transport": "Bus"
}

def predict_late(emp):
  if emp["Distance_KM"]>15 and emp["Travel_Time_Min"]>60:
    return "Yes"
  else:
    return "No"

print("Prediction: ",predict_late(new_employee))

# TASK 9 — Test Another New Employee
new_employee2={
    "Distance_KM": 12,
"Travel_Time_Min":55,
"Previous_Late_Count" : 6,
"Weather":"Rain",
"Transport": "Bus"
}
print("Employee Distance :",new_employee2["Distance_KM"],"KM")
print("Travel Time:",new_employee2["Travel_Time_Min"],"minutes")
print("Prediction:",predict_late(new_employee2))
# Question: Does this necessarily mean the employee will actually be on time?
# No. The employee may still arrive late because the current rule considers only distance
#  and travel time. It ignores other potentially useful factors such as previous late arrivals,
#  weather, and transport type. Therefore, a rule-based prediction is not a
#  guarantee of the actual outcome.

# TASK 10 — Rule-Based System vs Machine Learning
print("RULE-BASED SYSTEM")
print("-----------------")
print("Programmer manually defines conditions.")
print("Example:")
print("Distance > 15 AND Travel Time > 60 → Late\n")

print("MACHINE LEARNING SYSTEM")
print("-----------------------")
print("Model learns patterns from historical data.")
print("The programmer provides data and the expected outcome,")
print("and the model learns relationships from the data.")


# Final Question

# The company now has 50 additional attributes such as:
# Day_of_Week
# Traffic_Level
# Weather
# Transport
# Previous_Late_Count
# Sleep_Hours
# Distance_KM
# Travel_Time_Min

# Question: Why may a Machine Learning approach become more useful than writing hundreds of rules manually?
# Machine Learning becomes more useful when a problem has many attributes because manually writing
# rules for every possible combination of conditions becomes complex, difficult to maintain, and
# may fail to cover new situations. A Machine Learning model can learn relationships and
# patterns among multiple features from historical data and use those learned patterns to make
# predictions on new, unseen records. However, Machine Learning does not guarantee correct
# predictions; its accuracy depends on the quality and representativeness of the training data and
# the model.

# FINAL EXPECTED OUTPUT
print(" ========== EMPLOYEE ATTENDANCE ANALYSIS ==========")
print("\nTotal Employees        :",len(df))
print("\nLate Employees         :",late_counts["Yes"])
print("Not Late Employees     :",late_counts["No"])
print("\nAverage Travel Time")
print("Late                   :",late," minutes")
print("Not Late               :",not_late," minutes")
print("\nRule-Based Accuracy    :",f"{accuracy:.0f}%")
print("\nNew Employee 1")
print("Prediction             :",predict_late(new_employee))
print("\nNew Employee 2")
print("Prediction             :",predict_late(new_employee2))
