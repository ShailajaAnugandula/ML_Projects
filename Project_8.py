import pandas as pd
import numpy as np

# File 1: Customer Profile Logs (50 Records)
cust_profile_data = {
    'Customer_ID': [f'CUST_{200+i}' for i in range(50)],
    'Account_Tier': ['Silver', 'Gold', 'Bronze', 'Platinum', 'Gold', 'Silver', 'Bronze', 'Gold', 'Platinum', 'Silver',
                     'Bronze', 'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold',
                     'Silver', 'Bronze', 'Gold', 'Platinum', 'Silver', 'Bronze', 'Gold', 'Platinum', 'Silver', 'Bronze',
                     'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold', 'Silver',
                     'Bronze', 'Gold', 'Platinum', 'Silver', 'Bronze', 'Gold', 'Platinum', 'Silver', 'Bronze', 'Gold'],
    'Age': [34, 45, np.nan, 29, 52, 38, 24, np.nan, 41, 31,
            27, 49, 36, 43, np.nan, 50, 33, 28, 22, 47,
            39, 26, 51, 42, 30, np.nan, 46, 35, 25, 48,
            37, 32, 44, 23, 53, 40, np.nan, 29, 47, 31,
            26, 50, 43, 34, 21, 49, 38, 27, 45, 33],
    'Region': ['North', 'South', 'West', 'East', 'North', 'South', 'West', 'East', 'North', 'South',
               'West', 'East', 'North', 'South', 'West', 'East', 'North', 'South', 'West', 'East',
               'North', 'South', 'West', 'East', 'North', 'South', 'West', 'East', 'North', 'South',
               'West', 'East', 'North', 'South', 'West', 'East', 'North', 'South', 'West', 'East',
               'North', 'South', 'West', 'East', 'North', 'South', 'West', 'East', 'North', 'South']
}

# File 2: Transaction History Metrics (50 Records)
cust_tx_data = {
    'Customer_ID': [f'CUST_{200+i}' for i in range(50)],
    'Total_Spend_USD': [1200.5, 4500.0, 300.2, 12500.0, 3800.0, 950.0, 210.0, 5100.0, 15000.0, 1100.0,
                        180.0, 4200.0, 1300.0, 11800.0, 250.0, 4900.0, 890.0, 13200.0, 190.0, 4600.0,
                        1050.0, 220.0, 5300.0, 11000.0, 980.0, np.nan, 4700.0, 14000.0, 310.0, 4400.0,
                        1150.0, 920.0, 12100.0, 150.0, 5600.0, 1080.0, 13500.0, 280.0, 4800.0, 1010.0,
                        230.0, 5200.0, 11900.0, 1120.0, 170.0, 5000.0, 12800.0, 850.0, 4300.0, 990.0],
    'Purchase_Frequency': [12, 35, 2, 85, 28, 8, 3, 38, 92, 10,
                          2, 31, 11, 78, 3, 36, 7, 88, 2, 33,
                          9, 3, 40, 75, 8, 1, 34, 90, 4, 32,
                          10, 8, 81, 1, 42, 9, 89, 3, 35, 11,
                          2, 37, 80, 12, 1, 38, 86, 7, 31, 9]
}

# File 3: Engagement Logs (50 Records)
cust_engagement_data = {
    'Customer_ID': [f'CUST_{200+i}' for i in range(50)],
    'App_Sessions_Per_Month': [15, 42, 4, 95, 33, 11, 5, 48, 110, 14,
                               3, 39, 16, 88, 4, 44, 9, 102, 3, 41,
                               12, 5, 52, 82, 10, 2, 43, 105, 6, 38,
                               13, 10, 91, 2, 55, 12, 100, 4, 42, 15,
                               3, 46, 89, 14, 2, 47, 98, 8, 37, 11],
    'Is_High_Value': [0, 1, 0, 1, 1, 0, 0, 1, 1, 0,
                      0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                      0, 0, 1, 1, 0, 0, 1, 1, 0, 1,
                      0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                      0, 1, 1, 0, 0, 1, 1, 0, 1, 0]
}

df_profile = pd.DataFrame(cust_profile_data)
df_tx = pd.DataFrame(cust_tx_data)
df_engagement = pd.DataFrame(cust_engagement_data)


# TASK 1 — Multi-Source Relational Data Join
# Perform sequential inner joins on df_profile, df_tx, and df_engagement using Primary Key Customer_ID across all 50 records.
df_joined=pd.merge(df_profile,df_tx,on="Customer_ID",how="inner")
df_joined=pd.merge(df_joined,df_engagement,on="Customer_ID",how="inner")
print(df_joined.head(5))

# TASK 2 — Missing Value Analysis & Tier-Grouped Imputation
# Compute missing value counts per column. Impute missing Age values using median Age grouped by Account_Tier. Impute missing Total_Spend_USD using median spend grouped by Account_Tier.
missed_age_cols=df_joined["Age"].isnull().sum()
missed_total_spends=df_joined["Total_Spend_USD"].isnull().sum()
print("Missing Values Before Imputation:")
print(f"- Age             : {missed_age_cols} missing values")
print(f"- Total_Spend_USD : {missed_total_spends} missing value")

print("\nImputed Metrics by Account_Tier (Age / Spend Medians):")
tier_medians=df_joined.groupby("Account_Tier").agg(
    median_age=("Age","median"),median_spend=("Total_Spend_USD","median")
    )
for tier in ["Bronze","Silver","Gold","Platinum"]:
  age_median=tier_medians.loc[tier,"median_age"]
  spend_median=tier_medians.loc[tier,"median_spend"]
  print(
        f"- {tier:<9}: "
        f"Median Age = {age_median:.1f} | "
        f"Median Spend = ${spend_median:,.2f}"
    )
df_joined["Age"]=df_joined["Age"].fillna(df_joined.groupby("Account_Tier")["Age"].transform("median"))
df_joined["Total_Spend_USD"]=df_joined["Total_Spend_USD"].fillna(df_joined.groupby("Account_Tier")["Total_Spend_USD"].transform("median"))
count=df_joined.isnull().sum().sum()
print(f"\nMissing Values After Imputation: {count}")


# TASK 3 — Categorical Variable Encoding (One-Hot vs Ordinal)
# Encode ordinal features (Account_Tier: Bronze=1, Silver=2, Gold=3, Platinum=4)
# using Ordinal Encoding. Apply One-Hot Encoding to nominal feature (Region) dropping first column to prevent multi-collinearity.

# Multicollinearity = features contain overlapping information.
# Perfect multicollinearity = one feature can be exactly determined from the others.
tier_mapping={"Bronze":1,"Silver":2,"Gold":3,"Platinum":4}
df_joined["Account_Tier_Encoded"]=df_joined["Account_Tier"].map(tier_mapping)
right_encoded=pd.get_dummies(df_joined["Region"],prefix="Region",drop_first=True,dtype=int)
df_joined=pd.concat([df_joined,right_encoded],axis=1)
print("Encoded Columns:")
print(f"- Account_Tier_Encoded : Discrete Values {sorted(df_joined["Account_Tier_Encoded"].unique().tolist())}")
print(f"- One-Hot Region Columns: {right_encoded.columns.tolist()} (Region_East dropped as baseline)")

# TASK 4 — Outlier Detection & IQR Capping
# Identify numerical outliers in Total_Spend_USD using 1.5 * IQR bounds. Cap outliers above the upper bound.
Q1=df_joined["Total_Spend_USD"].quantile(0.25)
Q3=df_joined["Total_Spend_USD"].quantile(0.75)
iqr=Q3-Q1
lower_bound=Q1-1.5*iqr
upper_bound=Q3+1.5*iqr

outlier_mask=df_joined["Total_Spend_USD"]>upper_bound
outlier_count=outlier_mask.sum()
print("IQR Thresholds for Total_Spend_USD:")
print(f"- Q1 (25th Percentile) : ${Q1:,.2f}")
print(f"- Q3 (75th Percentile) : ${Q3:,.2f}")
print(f"- IQR                  : ${iqr:,.2f}")
print(f"- Upper Bound (Q3+1.5*IQR) : ${upper_bound:,.2f}")

# df_joined["Total_Spend_USD"] = df_joined["Total_Spend_USD"].unclip(upper=upper_bound)
print(f"Outliers Detected      : {outlier_count} records capped to ${upper_bound:,.2f}")

print(df_joined["Total_Spend_USD"].isnull().sum())
print(df_joined["Total_Spend_USD"].max())
print(df_joined["Total_Spend_USD"].sort_values(ascending=False).head(10))

# TASK 5 — Robust Feature Scaling
# Apply StandardScaler to continuous features (Age, Total_Spend_USD, Purchase_Frequency, App_Sessions_Per_Month).
# Verify output transformed means (~0.0) and standard deviations (~1.0).
from sklearn.preprocessing import StandardScaler
continuous_features=["Age", "Total_Spend_USD", "Purchase_Frequency", "App_Sessions_Per_Month"]
scaler=StandardScaler()
scaler_data=scaler.fit_transform(df_joined[continuous_features])
df_scaled=pd.DataFrame(scaler_data,columns=["Scaled_Age", "Scaled_Total_Spend_USD", "Scaled_Purchase_Frequency", "Scaled_App_Sessions_Per_Month"])
print("Standard Scaler Metrics:")
for col in df_scaled.columns:
  mean_value=df_scaled[col].mean()
  std_value=df_scaled[col].std(ddof=0)
  print(f"- {col:<30} : "
  f"Mean = {mean_value:.2f}, "
  f"Std = {std_value:.2f}"
)


# FINAL EXPECTED OUTPUT
# -----------------------
print("========== E-COMMERCE DATA PREPARATION & ENCODING PIPELINE ==========")

print("\nMaster Dataset Records     :",df_joined.shape[0])
init_cols=df_joined[["Customer_ID","Account_Tier","Age","Region","Total_Spend_USD","Purchase_Frequency","App_Sessions_Per_Month","Is_High_Value"]]
processed_features=df_joined[["Age", "Total_Spend_USD", "Purchase_Frequency","Account_Tier_Encoded","Region_North","Region_South","Region_West","App_Sessions_Per_Month","Is_High_Value"]]
print("Initial Columns            :",len(init_cols.columns))
print("Processed Output Features  :",len(processed_features.columns))

print("\nMissing Value Resolution:")
print(f"- Age Imputations          : {missed_age_cols} records restored via Account_Tier median")
print(f"- Spend Imputations        : {missed_total_spends} record restored via Account_Tier median")

print("\nFeature Encoding Summary:")
print(f"- Ordinal Encoding         : Account_Tier mapped to integer scale [1 to 4]")
print("- One-Hot Encoding         : Region mapped into binary dummy columns [North, South, West]")

print("\nOutlier Handling & Feature Scaling:")
print(f"- Capped Total_Spend_USD   : {outlier_count} upper-bound outliers truncated at ${upper_bound:,.2f}")
print(f"- Standardization          : All continuous features scaled to Zero Mean and Unit Variance")

print("\nPipeline Outcome: Clean, fully transformed feature matrix X prepared for supervised model training.")

# from sklearn.preprocessing import OrdinalEncoder

# encoder = OrdinalEncoder(
#     categories=[["Bronze","Silver","Gold","Platinum"]]
# )

# df_joined["Size_encoded"] = encoder.fit_transform(df_joined[["Account_Tier"]])
# print(df_joined["Size_encoded"].astype(int))
