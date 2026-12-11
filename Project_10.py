import pandas as pd
import numpy as np

# File 1: Policyholder Information (50 Records)
policyholder_data = {
    'Policy_ID': [f'POL_{700+i}' for i in range(50)],
    'Driver_Age': [22, 45, 34, 60, 28, 50, 19, 41, 33, 55,
                   24, 48, 31, 62, 26, 52, 20, 43, 36, 58,
                   23, 46, 32, 61, 27, 51, 21, 42, 35, 56,
                   25, 49, 30, 63, 29, 53, 22, 44, 37, 59,
                   24, 47, 33, 64, 28, 54, 20, 40, 38, 57],
    'Credit_Score': [610, 750, 680, 810, 640, 780, 580, 720, 690, 790,
                     620, 760, 670, 820, 630, 770, 590, 730, 700, 800,
                     615, 755, 675, 815, 635, 775, 585, 725, 695, 795,
                     625, 765, 665, 825, 645, 785, 600, 735, 705, 805,
                     618, 758, 678, 818, 638, 778, 592, 722, 698, 788]
}

# File 2: Vehicle Risk Records (50 Records)
vehicle_data = {
    'Policy_ID': [f'POL_{700+i}' for i in range(50)],
    'Vehicle_Age_Yrs': [12, 3, 7, 1, 9, 2, 14, 4, 6, 2,
                        11, 2, 8, 1, 10, 3, 13, 5, 6, 1,
                        12, 3, 7, 1, 9, 2, 14, 4, 5, 2,
                        10, 2, 8, 1, 9, 3, 13, 4, 6, 1,
                        11, 3, 7, 1, 10, 2, 14, 5, 6, 2],
    'Annual_Mileage_KM': [22000, 11000, 15000, 8000, 18000, 9500, 25000, 12000, 14000, 9000,
                          21000, 10500, 16000, 7500, 19000, 9800, 24000, 12500, 14500, 8500,
                          22500, 11200, 15200, 8200, 18200, 9600, 25500, 12200, 13800, 9100,
                          20500, 10800, 16200, 7800, 18800, 10000, 24500, 12800, 14200, 8800,
                          21800, 11100, 15800, 8100, 18500, 9700, 25200, 12100, 14100, 9200]
}

# File 3: Claim History Target (50 Records)
claim_data = {
    'Policy_ID': [f'POL_{700+i}' for i in range(50)],
    'Made_Claim': [1, 0, 0, 0, 1, 0, 1, 0, 0, 0,
                   1, 0, 0, 0, 1, 0, 1, 0, 0, 0,
                   1, 0, 0, 0, 1, 0, 1, 0, 0, 0,
                   1, 0, 0, 0, 1, 0, 1, 0, 0, 0,
                   1, 0, 0, 0, 1, 0, 1, 0, 0, 0] # 15 Claims (30%), 35 No Claims (70%)
}

df_policy = pd.DataFrame(policyholder_data)
df_vehicle = pd.DataFrame(vehicle_data)
df_claim = pd.DataFrame(claim_data)

df_joined=pd.merge(df_policy,df_vehicle,on="Policy_ID",how="inner")
df_joined=pd.merge(df_joined,df_claim,on="Policy_ID",how="inner")
df_joined.head(5)

X=df_joined.drop(columns=["Policy_ID","Made_Claim"])
y=df_joined["Made_Claim"]

from sklearn.model_selection import KFold
kf=KFold(n_splits=5,shuffle=True,random_state=42)
print("K-Fold Splitting Summary (5 Folds):")
claims_pct=[]
for fold,(train_index,val_index) in enumerate(kf.split(X),start=1):
  X_train_fold = y.iloc[train_index]
  y_val_fold = y.iloc[val_index]

  claims=(y_val_fold==1).sum()
  claim_pct=(claims/len(y_val_fold))*100
  claims_pct.append(claim_pct)
  print(f"- Fold {fold} Validation : {len(val_index)} Records | Target Claims: {claims} ({claim_pct:.1f}%)")

print(
    f"\nTarget Variance     : "
    f"Claim ratio varies significantly across folds "
    f"({min(claims_pct):.1f}% to {max(claims_pct):.1f}%)."
)

from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
print("Stratified K-Fold Splitting Summary (5 Folds):")
s_claims_pct=[]
for fold,(train_index,val_index) in enumerate(skf.split(X,y),start=1):
  y_val_fold = y.iloc[val_index]

  sclaims=(y_val_fold==1).sum()
  s_claim_pct=(sclaims/len(y_val_fold))*100
  s_claims_pct.append(s_claim_pct)
  print(f"- Fold {fold} Validation : {len(val_index)} Records | Target Claims: {sclaims} ({s_claim_pct:.1f}%)")

print(
    f"\nTarget Variance     : "
    f"Claim ratio varies significantly across folds "
    f"({min(s_claims_pct):.1f}%)."
)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
model=LogisticRegression(max_iter=1000)
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

fold_accuracies=[]
print("Logistic Regression 5-Fold Accuracy Scores:")
for fold,(train_index,val_index) in enumerate(skf.split(X,y),start=1):
  X_train = X.iloc[train_index]
  X_val = X.iloc[val_index]

  y_train = y.iloc[train_index]
  y_val = y.iloc[val_index]

  model.fit(X_train,y_train)
  y_pred=model.predict(X_val)
  accuracy=accuracy_score(y_val,y_pred)
  fold_accuracies.append(accuracy)
  print(f"- Fold {fold} : {accuracy*100:.1f}%")
mean_accuracy=sum(fold_accuracies)/len(fold_accuracies)
std_deviation=(sum((x-mean_accuracy)**2 for x in fold_accuracies)/len(fold_accuracies))**0.5

print(f"Mean Validation Accuracy : {mean_accuracy*100:.1f}% (+/- {std_deviation:.1f}%)")

print(f"DIAGNOSTIC MATRIX:"
f"\n1. Underfitting  : High Training Error, High Validation Error (Model is too simple)."
f"\n2. Overfitting   : Very Low Training Error, High Validation Error (Model memorizes noise)."
f"\n3. Optimal Model : Low Training Error, Low Validation Error (Model generalizes well).")

print("========== CROSS-VALIDATION & OVERFITTING DIAGNOSTICS ==========")

print("\nMaster Insurance Dataset Records : ",X.shape[0])
features=X.columns.tolist()
print(f"Features (X)                     : {[x for x in features]}")
print(f"Target (y)                       : Made_Claim ({min(s_claims_pct):.1f}% Positive Rate")

print("\nCross-Validation Comparison:")
print(f"- Standard K-Fold (5 Splits)     : High fold variance (Validation positive rate: {min(claims_pct):.1f}% - {max(claims_pct):.1f}%")
print(f"- Stratified K-Fold (5 Splits)   : Zero fold variance (Validation positive rate fixed at {min(s_claims_pct):.0f}%")

print("\nBaseline Evaluation Results:")
print(f"- Mean CV Accuracy Score         : {mean_accuracy*100:.1f}% (+/- {std_deviation}%)")

print("\nConclusion:")
print("Stratified K-Fold Cross-Validation ensures robust, low-variance evaluation on imbalanced risk data by maintaining consistent label distributions across all cross-validation folds.")
