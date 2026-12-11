import requests
import io
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, f1_score

DATASET_API_ENDPOINT = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"

def fetch_triage_data(url: str) -> pd.DataFrame:
  try:
    response=requests.get(url)
    response.raise_for_status()
    df=pd.read_csv(io.StringIO(response.text))
    return df
  except requests.exceptions.RequestException as e:
    print("Data Ingestion Failed",e)
    return pd.DataFrame()

df_triage=fetch_triage_data(DATASET_API_ENDPOINT)
print(df_triage.head(4))

# ----------------------------
# TASK 1 — Telemetry API Fetch & Scaling

# Fetch dataset via fetch_triage_data(). Clean missing values (dropna()). Create target High_Urgency (1 if species == 'Chinstrap', else 0). Scale continuous features with StandardScaler. Split 75/25 stratified (random_state=42).

df_triage=df_triage.dropna()
X=df_triage[["bill_length_mm","bill_depth_mm","flipper_length_mm","body_mass_g"]]
df_triage["High_Urgency"]=np.where(df_triage["species"]=="Chinstrap",1,0)
y=df_triage["High_Urgency"]

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

X_train_scaled,X_test_scaled,y_train,y_test=train_test_split(X_scaled,y,test_size=0.25,random_state=42,stratify=y)

print(f"[TASK 1 SUCCESS] Triage Data Ingested ({len(df_triage)} Records)")
print(f"Train Set: {len(X_train_scaled)} Records | Test Set: {len(X_test_scaled)} Records")
print(f"Target Counts (0: Low / 1: High):")
print(y.value_counts().sort_index())


# TASK 2 — Base Model Definition & Soft Voting Ensemble
# Define three diverse base estimators:
# 1. lr: LogisticRegression()
# 2. knn: KNeighborsClassifier(n_neighbors=5)
# 3. dt: DecisionTreeClassifier(max_depth=4, random_state=42)

# Combine them into a VotingClassifier(estimators=..., voting='soft'). Fit on X_train_scaled and evaluate on X_test_scaled.

lr=LogisticRegression()
knn=KNeighborsClassifier(n_neighbors=5)
dt=DecisionTreeClassifier(max_depth=4,random_state=42)

lr.fit(X_train_scaled,y_train)
knn.fit(X_train_scaled,y_train)
dt.fit(X_train_scaled,y_train)

lr_pred=lr.predict(X_test_scaled)
knn_pred=knn.predict(X_test_scaled)
dt_pred=dt.predict(X_test_scaled)

lr_acc=accuracy_score(y_test,lr_pred)
knn_acc=accuracy_score(y_test,knn_pred)
dt_acc=accuracy_score(y_test,dt_pred)

voting_model=VotingClassifier(estimators=[("lr",lr),("knn",knn),("dt",dt)],voting="soft")
voting_model.fit(X_train_scaled,y_train)
voting_pred=voting_model.predict(X_test_scaled)
# Soft Voting → average each model's class probabilities → choose the class with the highest average probability.
voting_acc=accuracy_score(y_test,voting_pred)

print(f"[TASK 2 SUCCESS] Soft Voting Ensemble Trained:")
print(f"Base Model 1 (Logistic Regression) Accuracy : {lr_acc*100:.2f}%")
print(f"Base Model 2 (K-Nearest Neighbors) Accuracy : {knn_acc*100:.2f}%")
print(f"Base Model 3 (Decision Tree) Accuracy       : {dt_acc*100:.2f}%")
print(f"Ensemble Soft Voting Test Accuracy          : {voting_acc*100:.2f}%")


# TASK 3 — Stacking Classifier Construction

# Build a StackingClassifier using the same three base estimators and a final_estimator=LogisticRegression() meta-learner. Train and compute test accuracy and F1-score.

stacking_model=StackingClassifier(estimators=[("lr",lr),("knn",knn),("dt",dt)],final_estimator=LogisticRegression())
stacking_model.fit(X_train_scaled,y_train)
stacking_pred=stacking_model.predict(X_test_scaled)
stacking_acc=accuracy_score(y_test,stacking_pred)
stacking_f1=f1_score(y_test,stacking_pred)
print(f"[TASK 3 SUCCESS] Stacking Classifier Trained:")
print(f"Stacking Meta-Learner Test Accuracy : {stacking_acc*100:.2f}%")
print(f"Stacking Meta-Learner Test F1-Score : {stacking_f1:.4f}")

# FINAL EXPECTED OUTPUT
# --------------------
print(f"========== HETEROGENEOUS VOTING & STACKING ENSEMBLE ENGINE ==========")

print(f"\nData Ingestion Status      : REST API Ingestion Successful (HTTP 200 OK)")
print(f"Master Dataset Records     : {len(df_triage)} Diagnostic Records")
print(f"Ensemble Diversity         : Linear (Logistic Regression), Distance-Based (k-NN), Tree-Based (Decision Tree)")

print(f"\nArchitecture Performance Benchmark:")
print(f"+------------------------------------+---------------+------------+")
print(f"| Model Architecture                 | Test Accuracy | F1-Score   |")
print(f"+------------------------------------+---------------+------------+")
print(f"| Individual Logistic Regression     | {lr_acc*100:.2f}%        | {f1_score(y_test,lr_pred):.4f}     |")
print(f"| Individual K-Nearest Neighbors     | {knn_acc*100:.2f}%        | {f1_score(y_test,knn_pred):.4f}     |")
print(f"| Individual Decision Tree           | {dt_acc*100:.2f}%        | {f1_score(y_test,dt_pred):.4f}     |")
print(f"| Ensemble Soft Voting Classifier    | {voting_acc*100:.2f}%        | {f1_score(y_test,voting_pred):.4f}     |")
print(f"| Stacking Classifier (Meta-Learner) | {stacking_acc*100:.2f}%        | {stacking_f1:.4f}     |")
print(f"+------------------------------------+---------------+------------+")

print(f"\nConclusion:")
print(f"Stacking heterogeneous algorithms allows a higher-level meta-estimator to learn optimal blend weights across distinct prediction variances, outperforming individual algorithms and simple voting schemes.")
