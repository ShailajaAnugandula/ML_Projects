import requests
import io
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

DATASET_API_ENDPOINT = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"

def fetch_network_logs(url:str)->pd.DataFrame:
  try:
    response=requests.get(url)
    response.raise_for_status()
    df=pd.read_csv(io.StringIO(response.text))
    return df
  except requests.exceptions.RequestException as e:
    print("Data Ingestion Failed",e)
    return pd.DataFrame()

# TASK 1 — Telemetry REST API Ingestion & Target Setup
# Fetch raw logs via fetch_network_logs(). Clean missing values (dropna()).
# Map target species to binary indicator Outage_Risk (1 if species == 'Gentoo', else 0).
# Scale numeric features using StandardScaler.
df_network=fetch_network_logs(DATASET_API_ENDPOINT)
print(df_network.head(5))

df_network=df_network.dropna()
X=df_network[["bill_length_mm","bill_depth_mm","flipper_length_mm","body_mass_g"]]
df_network["Outage_Risk"]=np.where(df_network["species"]=="Gentoo",1,0)
y=df_network["Outage_Risk"]

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
print(f"[TASK 1 SUCCESS] Network Log API Ingested ({len(df_network)} Clean Records)")
print("Class Ratios (0: Stable / 1: Outage Risk):")
print(y.value_counts())

# TASK 2 — Train-Test Split Strategy
# Split dataset 70/30 into Training and Testing sets with stratification (random_state=42).
X_train_scaled,X_test_scaled,y_train,y_test=train_test_split(X_scaled,y,test_size=0.3,random_state=42,stratify=y)
print("[TASK 2 SUCCESS] Stratified Split Execution:")
print(f"Train Records: {len(X_train_scaled)} | Test Records: {len(X_test_scaled)}")

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Class Distribution:")
print(y_test.value_counts().sort_index())

# TASK 3 — Early Stopping Gradient Boosting Implementation
# Fit a GradientBoostingClassifier with:
# - n_estimators=500
# - learning_rate=0.05
# - validation_fraction=0.15
# - n_iter_no_change=10
# - tol=1e-4
# - random_state=42
# Output the actual number of trees built before early stopping was triggered.

gb_model=GradientBoostingClassifier(n_estimators=500,
                                    learning_rate=0.05,
                                    validation_fraction=0.15,
                                    n_iter_no_change=10,
                                    tol=1e-4,
                                    random_state=42)
gb_model.fit(X_train_scaled,y_train)

X_gb_train,X_gb_val,y_gb_train,y_gb_val=train_test_split(X_train_scaled,y_train,test_size=0.15,random_state=42,stratify=y_train)
validation_losses=[]
for y_prob in gb_model.staged_predict_proba(X_gb_val):
  loss=log_loss(y_gb_val,y_prob)
  validation_losses.append(loss)

stopped_validation_loss=validation_losses[gb_model.n_estimators_-1]

print("[TASK 3 SUCCESS] Early Stopping Gradient Boosting Trained:")
print(f"Configured Max Trees   : {gb_model.n_estimators}")
print(f"Actual Trees Fitted    : {gb_model.n_estimators_} (Early Stopping Triggered)")
print(f"Validation Loss Stopped : {stopped_validation_loss:.4f}")


# TASK 4 — Model Accuracy & Loss Evaluation

# Evaluate the early-stopped model on X_test_scaled. Compute Accuracy, Log Loss, and ROC-AUC Score.

y_test_pred=gb_model.predict(X_test_scaled)
y_test_prob=gb_model.predict_proba(X_test_scaled)

accuracy=accuracy_score(y_test,y_test_pred)
log_loss_score=log_loss(y_test,y_test_prob)
roc_auc=roc_auc_score(y_test,y_test_prob[:,1])

print("[TASK 4 SUCCESS] Evaluation Metrics:")
print(f"Test Accuracy : {accuracy*100:.2f}%")
print(f"Test Log Loss : {log_loss_score:.4f}")
print(f"Test ROC-AUC  : {roc_auc:.4f}")

# FINAL EXPECTED OUTPUT
# --------------------
print("========== GRADIENT BOOSTING & EARLY STOPPING OPTIMIZATION ==========")

print(f"\nData Ingestion Status      : REST API Ingestion Successful (HTTP 200 OK)")
print(f"Master Dataset Records     : {len(df_network)} Telemetry Records")
print(f"Model Architecture         : GradientBoostingClassifier (Early Stopping Enabled)")

print(f"\nEarly Stopping Audit:")
print(f"- Maximum Tree Boundary    : {gb_model.n_estimators} Trees")
print(f"- Optimal Stopped Trees    : {gb_model.n_estimators_} Trees")
compute_reduction=(gb_model.n_estimators-gb_model.n_estimators_)/gb_model.n_estimators*100
print(f"- Compute Savings          : {compute_reduction:.2f}% reduction in redundant boosting iterations")

print(f"\nPerformance Metrics:")
print(f"- Test Accuracy            : {accuracy*100:.2f}%")
print(f"- Test Log Loss            : {log_loss_score:.4f}")
print(f"- Test ROC-AUC             : {roc_auc:.4f}")

print(f"\nConclusion:")
print(f"Monitoring out-of-fold validation loss during gradient boosting prevents over-parameterization, stopping training as soon as test generalization peaks.")
