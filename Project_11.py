import requests
import io
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


FLOW_LOGS_API_ENDPOINT = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
HOST_TELEMETRY_API_ENDPOINT = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

#   TASK 1 — Live API Ingestion & Feature PreprocessingFetch both datasets via fetch_api_data().
#   Clean penguins.csv by dropping rows with missing values (dropna()). Map target species to binary classification
# (Adelie -> 0, Other -> 1). Extract continuous features (bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g).
def fetch_api_data(url:str)->pd.DataFrame:
  response=requests.get(url)
  response.raise_for_status()
  df=pd.read_csv(io.StringIO(response.text))
  return df

df_flow=fetch_api_data(FLOW_LOGS_API_ENDPOINT)
df_host=fetch_api_data(HOST_TELEMETRY_API_ENDPOINT)
print(df_flow.shape)
print(df_host.shape)
df_flow.head(5)


df_host.head(5)

df_flow_clean=df_flow.dropna().copy()
df_flow_clean

df_flow_clean["Is_Anomalous"]=(df_flow_clean["species"]!="Adelie").astype(int)
print(df_flow_clean["Is_Anomalous"].value_counts().sort_index())

df_flow_clean.head(3)

features=["bill_length_mm","bill_depth_mm","flipper_length_mm",	"body_mass_g"]
df_network=df_flow_clean[features+["Is_Anomalous"]].copy()
print("[TASK 1 SUCCESS] API Data Fetched Successfully!")
print("Processed Network Logs Shape: ",df_network.shape)
print("Class Distribution (0: Normal / 1: Anomalous):")
print(df_network["Is_Anomalous"].value_counts().sort_index())
print(df_network.head(3))

# TASK 2 — Stratified Train-Test Split & Feature Scaling
# Separate predictive features from the target variable (Is_Anomalous). Perform a 70% Train / 30% Test split
# stratified on the target label using random_state=42. Scale continuous features using StandardScaler.
X=df_network.drop(columns=["Is_Anomalous"])
y=df_network["Is_Anomalous"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

train_counts=y_train.value_counts().sort_index()
test_counts=y_test.value_counts().sort_index()

print("[TASK 2 SUCCESS] Data Partitioned & Scaled.")
print("Training Features Shape :",X_train_scaled.shape)
print("Testing Features Shape  :",X_test_scaled.shape)
print(f"Train Target Balance    : 0 -> {train_counts.get(0,0)} | 1 -> {train_counts.get(1,0)}")
print(f"Test Target Balance     : 0 -> {test_counts.get(0,0)}  | 1 -> {test_counts.get(1,0)}")

# TASK 3 — Logistic Regression Fitting & Coefficient InspectionFit a LogisticRegression(random_state=42)
# model on X_train_scaled. Extract and display the intercept (beta_0) and feature coefficients (beta_i) paired with feature names.
model=LogisticRegression(random_state=42)
model.fit(X_train_scaled,y_train)
intercept=model.intercept_[0]
coef=model.coef_[0]
print("[TASK 3 SUCCESS] Logistic Regression Model Trained.")
print(f"Model Intercept (Beta_0): [{intercept:.4f}]")

print(f"Feature Coefficients (Beta_i):")
for feature,coeff in zip(X.columns,coef):
  print(f"- {feature:<20} : {coeff:.4f}")



# TASK 4 — Probability Extraction & Sigmoid Output AuditCompute prediction probabilities
# P(Y=1|X) on X_test_scaled using predict_proba(). Print raw probabilities and assigned risk levels (High Risk if P > 0.50, else Low Risk) for the first 5 test samples.
probabilities=model.predict_proba(X_test_scaled)
anomalous_prob=probabilities[:,1]
print(" [TASK 4 SUCCESS] Probabilities Evaluated for Test Samples:")
for i in range(5):
  probability=anomalous_prob[i]
  actual_label=y_test.iloc[i]
  risk="HIgh Risk" if probability>0.5 else "Low Risk"
  print(f"Sample {i+1} | P(Anomalous): {probability:.4f} | Label: {actual_label:.4f} | Assigned: {risk}")

# TASK 5 — Custom Decision Boundary Sensitivity AnalysisWrite an evaluation loop testing decision thresholds
# T belongsto [0.30, 0.50, 0.70]. Convert probabilities into binary decisions based on each threshold, calculating Accuracy, Precision, and Recall.
from sklearn.metrics import accuracy_score,precision_score,recall_score
thresholds=[0.30,0.50,0.70]
print("========== DECISION BOUNDARY SENSITIVITY ANALYSIS ==========")
for threshold in thresholds:
  y_predictions=(anomalous_prob>threshold).astype(int)
  accuracy=accuracy_score(y_test,y_predictions)
  precision=precision_score(y_test,y_predictions)
  recall=recall_score(y_test,y_predictions)
  print(f"Threshold: {threshold:.2f} | Accuracy: {accuracy*100:.1f}% | Precision: {precision:.4f} | Recall: {recall:.4f}")


print("========== API-DRIVEN LOGISTIC REGRESSION & DECISION BOUNDARY ENGINE ==========")

print("\nData Ingestion Status      : REST API Ingestion Successful (HTTP 200 OK)")
print(f"Master Dataset Records     : {df_flow_clean.shape[0]} (Cleaned & Preprocessed)")
print(f"Features Included          : {len(features)} Continuous Log Metrics {(x for x in features)}")
print(f"Target Output              : {y.name} (Binary Classification: 0 = Standard, 1 = Anomalous)")

print(f"\nModel Training Metrics:")
print(f"- Stratified Train Split   : {X_train_scaled.shape[0]} Records ({train_counts.get(0,0)} Normal / {train_counts.get(1,0)} Anomalous)")
print(f"- Stratified Test Split    : {X_test_scaled.shape[0]} Records ({test_counts.get(0,0)} Normal / {test_counts.get(1,0)} Anomalous)")
y_pred_default = (anomalous_prob >= 0.50).astype(int)

default_accuracy = accuracy_score(y_test, y_pred_default)
print(f"- \nBase Test Accuracy     : {default_accuracy*100:.1f}% (at Default 0.50 Threshold)")

print(f"\nSigmoid Probability Profiling:")
print(f"- Maximum Anomalous Prob   : {max(anomalous_prob)*100:.2f}%")
print(f"- Minimum Anomalous Prob   : {min(anomalous_prob)*100:.2f}%")
print(f"- Key Probability Drivers  :  bill_length_mm ({coef[0]:+.4f}), bill_depth_mm ({coef[1]:+.4f})")

print(f"\nDecision Threshold Tuning:")
for threshold in thresholds:
  y_predictions=(anomalous_prob>threshold).astype(int)
  accuracy=accuracy_score(y_test,y_predictions)
  precision=precision_score(y_test,y_predictions)
  recall=recall_score(y_test,y_predictions)
  print(f"Threshold @ {threshold:.2f} : {accuracy*100:.1f}% Accuracy | Precision: {precision:.4f} | Recall: {recall:.4f}")

print("\nConclusion:")
print(f"By implementing dynamic REST API fetching, the data pipeline dynamically ingests raw security logs over HTTP. Logistic Regression maps continuous features to calibrated sigmoid probability scores, enabling security operations teams to tune decision boundaries based on system risk tolerance.")


