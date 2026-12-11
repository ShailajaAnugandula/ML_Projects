import io
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import accuracy_score,precision_score,recall_score

HOST_TELEMETRY_API_ENDPOINT = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

# TASK 1 — REST API Ingestion & Target Binary TransformationFetch the raw dataset using fetch_telemetry_data().
# Rename feature columns to cloud metrics (sepal_length ->cpu_usage_pct, sepal_width ->memory_usage_pct,
# petal_length ->disk_io_rate, petal_width ->network_latency_ms). Map the species column to binary target
# Is_Failure (setosa ->0, other ->1).
def fetch_api_data(url:str) -> pd.DataFrame:
  try:
    response=requests.get(url)
    response.raise_for_status()
    df=pd.read_csv(io.StringIO(response.text))
    return df
  except requests.exceptions.RequestException as e:
    print("API request failed:",e)
    return pd.DataFrame()

df_telemetry=fetch_api_data(HOST_TELEMETRY_API_ENDPOINT)
df_telemetry.shape
df_telemetry.head(5)

df_telemetry=df_telemetry.rename(columns={
    "sepal_length":"cpu_usage_pct",
    "sepal_width" :"memory_usage_pct",
    "petal_length":"disk_io_rate",
    "petal_width":"network_latency_ms"
})

df_telemetry["Is_Failure"]=(
    df_telemetry["species"]!="setosa"
).astype(int)

df_telemetry=df_telemetry.drop(columns=["species"])
print(f"[TASK 1 SUCCESS] Telemetry API Data Ingested ({len(df_telemetry)}) Records")
print("Target Distribution (0: Normal / 1: Failure):")
print(df_telemetry["Is_Failure"].value_counts().sort_index())
print("Sample Feature Table:")
print(df_telemetry.head(3))


# TASK 2 — Stratified Data Partitioning
# Separate predictive features from the target (Is_Failure).
# Perform an 80/20 Stratified Train-Test Split using random_state=42 to retain balanced failure class ratios across both sets.

X=df_telemetry.drop(columns=["Is_Failure"])
y=df_telemetry["Is_Failure"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

train_counts=y_train.value_counts().sort_index()
test_counts=y_test.value_counts().sort_index()
print("[TASK 2 SUCCESS] Data Stratified & Split.")
print(f"Train Matrix Shape : {X_train.shape} | Target Counts: 0 -> {train_counts.get(0,0)}, 1 -> {train_counts.get(1,0)}")
print(f"Test Matrix Shape  : {X_test.shape}  | Target Counts: 0 -> {test_counts.get(0,0)}, 1 -> {test_counts.get(1,0)}")

# TASK 3 — Unpruned Decision Tree Training & Overfitting Audit

# Fit a baseline DecisionTreeClassifier(criterion='gini', random_state=42)
# without depth constraints. Compute accuracy scores on both training and test sets to demonstrate variance/overfitting.
tree_model=DecisionTreeClassifier(criterion="gini",random_state=42)
tree_model.fit(X_train,y_train)

y_train_pred=tree_model.predict(X_train)
y_test_pred=tree_model.predict(X_test)

train_accuracy=accuracy_score(y_train,y_train_pred)
test_accuracy=accuracy_score(y_test,y_test_pred)

overfit_pct=(test_accuracy-train_accuracy)*100

print("[TASK 3 SUCCESS] Unpruned Decision Tree Trained.")
print(f"Training Accuracy : {train_accuracy*100:.1f}%")
print(f"Testing Accuracy  : {test_accuracy*100:.2f}%")
print(f"Overfitting Gap   : {overfit_pct:.2f}%")

# TASK 4 — Gini Feature Importance & Rule Extraction
# Extract feature_importances_ to inspect top splitting attributes. Output human-readable decision rules using export_text().
feature_imp=tree_model.feature_importances_
df_imp=pd.DataFrame({
    "features":X.columns,
    "importance":feature_imp
    }).sort_values(by="importance",ascending=False)

print("[TASK 4 SUCCESS] Gini Feature Importances Extracted:")
for _,row in df_imp.iterrows():
  print(f"- {row["features"]:<20} : {row["importance"]:.4f}")

tree_rules=export_text(tree_model,feature_names=list(X.columns))
print("\nExtracted Tree Decision Structure:")
print(tree_rules)

# TASK 5 — Hyperparameter Pruning & Model Regularization
# Train a regularized decision tree by restricting tree depth (max_depth=2, min_samples_leaf=5). Evaluate training vs. testing accuracy to prove variance reduction.
# max_depth
# Controls how many levels downward we can go.
# min_samples_leaf
# Controls how small the final groups can be
pruned_tree_model=DecisionTreeClassifier(criterion="gini",random_state=42,max_depth=2,min_samples_leaf=5)
pruned_tree_model.fit(X_train,y_train)

y_trained_pred=pruned_tree_model.predict(X_train)
y_tested_pred=pruned_tree_model.predict(X_test)

train_acc=accuracy_score(y_train,y_trained_pred)
test_acc=accuracy_score(y_test,y_tested_pred)

acc=(test_acc-train_acc)*100
print("[TASK 5 SUCCESS] Pruned Decision Tree Trained (max_depth=2).")
print(f"Pruned Train Accuracy : {train_acc*100:.1f}%")
print(f"Pruned Test Accuracy  : {test_acc*100:.1f}%")
print(f"Variance Status       : {"Zero Overfitting Gap (Optimal Generalization" if acc==0.00 else acc}")

# FINAL EXPECTED OUTPUT
# ------------------------

print("========== API-DRIVEN DECISION TREE & OVERFITTING ENGINE ==========")

print(f"\nData Ingestion Status      : REST API Ingestion Successful (HTTP 200 OK)")
print(f"Master Dataset Records     : {len(df_telemetry)} Telemetry Logs")
print(f"Features Included          : {X.shape[1]} Continuous Metrics (cpu_usage_pct, memory_usage_pct, disk_io_rate, network_latency_ms)")
print(f"Target Output              : {y.name} (Binary Classification: 0 = Normal, 1 = Failure)")

print(f"\nModel Training Metrics:")
print(f"- Stratified Train Split   : {X_train.shape[0]} Records ({train_counts.get(0,0)} Normal / {train_counts.get(1,0)} Failure")
print(f"- Stratified Test Split    : {X_test.shape[0]} Records ({test_counts.get(0,0)} Normal / {test_counts.get(1,0)} Failure")
print(f"- Unpruned Tree Accuracy   : Train = {train_accuracy*100:.1f}% | Test = {test_accuracy*100:.1f}%")

print(f"\nFeature Importance Profiling:")
primary_feature = df_imp.iloc[0]["features"]
primary_importance = df_imp.iloc[0]["importance"]

secondary_feature = df_imp.iloc[1]["features"]
secondary_importance = df_imp.iloc[1]["importance"]
print(f"- Primary Root Split Feature: {primary_feature}(Gini Importance = {primary_importance:.4f}")
print(f"- Secondary Split Feature   : {secondary_feature} (Gini Importance = {secondary_importance:.4f}")

print(f"\nHyperparameter Pruning & Regularization:")
print(f"- Baseline Unpruned Tree    : {test_accuracy*100:.1f}% Test Accuracy (Slight overfitting on train split)")
print(f"- Pruned Tree (max_depth=2) : {test_acc*100:.1f}% Test Accuracy (Eliminated training variance)")

print("\nConclusion:")
print(f"By fetching telemetry data dynamically over HTTP REST endpoints, the pipeline evaluates system health in real\n"
f"time. Pruning the Decision Tree using depth boundaries prevents memorization of noise, achieving optimal\n"
f"generalization for automated failure detection.")


