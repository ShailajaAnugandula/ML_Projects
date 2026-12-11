import numpy as np
import pandas as pd
# File 1: User Activity Logs (50 Records)
activity_data = {
    'User_ID': [f'USR_{100+i}' for i in range(50)],
    'Device_ID': [f'DEV_{(i%10)+1}' for i in range(50)],
    'Daily_Listening_Mins': [180, 25, 210, 40, 190, 30, 220, 35, 175, 20, 195, 28, 205, 45, 185, 22, 215, 38, 170, 24, 200, 32, 225, 42, 180, 26, 210, 36, 190, 21, 198, 29, 208, 48, 178, 23, 218, 39, 172, 27, 202, 33, 222, 41, 182, 25, 212, 37, 188, 22],
    'Playlists_Created': [25, 2, 30, 3, 22, 1, 35, 4, 20, 1, 26, 2, 28, 4, 21, 1, 32, 3, 19, 1, 27, 2, 34, 4, 23, 2, 29, 3, 24, 1, 26, 2, 31, 5, 20, 1, 33, 3, 18, 2, 28, 3, 36, 4, 22, 1, 30, 3, 25, 1],
    'Skip_Ratio': [0.12, 0.65, 0.08, 0.58, 0.15, 0.70, 0.05, 0.60, 0.10, 0.75, 0.11, 0.62, 0.09, 0.55, 0.14, 0.68, 0.06, 0.59, 0.13, 0.72, 0.10, 0.64, 0.04, 0.56, 0.12, 0.66, 0.08, 0.57, 0.15, 0.74, 0.09, 0.61, 0.07, 0.54, 0.11, 0.69, 0.05, 0.58, 0.12, 0.63, 0.10, 0.65, 0.04, 0.55, 0.13, 0.67, 0.07, 0.58, 0.14, 0.71],
    'Podcast_Listening_Pct': [0.45, 0.05, 0.50, 0.10, 0.40, 0.02, 0.55, 0.08, 0.38, 0.01, 0.46, 0.04, 0.48, 0.12, 0.41, 0.03, 0.52, 0.09, 0.39, 0.02, 0.47, 0.06, 0.54, 0.11, 0.42, 0.05, 0.49, 0.08, 0.40, 0.01, 0.45, 0.04, 0.51, 0.13, 0.37, 0.02, 0.53, 0.09, 0.38, 0.05, 0.46, 0.07, 0.56, 0.10, 0.43, 0.03, 0.50, 0.08, 0.41, 0.02]
}

# File 2: Subscription Metadata (50 Records)
sub_data = {
    'User_ID': [f'USR_{100+i}' for i in range(50)],
    'Account_Age_Months': [24, 2, 36, 4, 18, 1, 48, 5, 12, 1, 28, 3, 32, 6, 16, 2, 42, 4, 14, 1, 30, 3, 44, 5, 20, 2, 34, 4, 22, 1, 26, 3, 38, 7, 15, 2, 46, 4, 13, 2, 29, 3, 50, 6, 17, 1, 35, 4, 21, 1],
    'Monthly_Fee_USD': [14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 14.99, 0.00, 9.99, 0.00, 14.99, 0.00, 14.99, 0.00]
}

# File 3: Device & Platform Logs (10 Records)
device_data = {
    'Device_ID': [f'DEV_{i}' for i in range(1, 11)],
    'Primary_OS': ['iOS', 'Android', 'iOS', 'Android', 'WebOS', 'iOS', 'Android', 'iOS', 'Android', 'Windows'],
    'App_Version_Code': [4.5, 4.1, 4.5, 4.2, 3.9, 4.5, 4.1, 4.5, 4.2, 4.0]
}

df_activity = pd.DataFrame(activity_data)
df_sub = pd.DataFrame(sub_data)
df_device = pd.DataFrame(device_data)


# TASK 1 — Multi-Table Unsupervised Dataset Merging
# Merge df_activity, df_sub, and df_device using relational keys (User_ID, Device_ID).
df_merge=pd.merge(df_activity,df_sub,on="User_ID",how="left")
df_merge=pd.merge(df_merge,df_device,on="Device_ID",how="left")
df_merge.head(5)

# TASK 2 — Paradigm & Label Absence Verification
# Verify shape, column types, and explicitly demonstrate the ABSENCE of a target label (y).

print("Total Combined Records :",df_merge.shape[0])
print("Total Combined Columns :",df_merge.shape[1])
print("Target Vector (y)      : ABSENT (Unsupervised Setup)")
print("Paradigm               : Unsupervised Learning / Clustering")

# TASK 3 — Feature Space Scale & Variance Inspection
# Extract numeric feature set X and inspect feature ranges to justify feature scaling.

print("Numeric Features (X) Range Analysis:")
print(f"- Daily_Listening_Mins : Min = {df_merge["Daily_Listening_Mins"].min()}, Max = {df_merge["Daily_Listening_Mins"].max()} (Span: 205)")
print(f"- Playlists_Created    : Min = {df_merge["Playlists_Created"].min()}, Max = {df_merge["Playlists_Created"].max()} (Span: 35)")
print(f"- Skip_Ratio           : Min = {df_merge["Skip_Ratio"].min()}, Max = {df_merge["Skip_Ratio"].max()} (Span: 0.71)")
print(f"- Podcast_Listening_Pct: Min = {df_merge["Podcast_Listening_Pct"].min()}, Max = {df_merge["Podcast_Listening_Pct"].max()} (Span: 0.55)")
print(f"- Account_Age_Months   : Min = {df_merge["Account_Age_Months"].min()}, Max = {df_merge["Account_Age_Months"].max()} (Span: 49)")

print("Scale Analysis: Daily_Listening_Mins dominates distance metrics due to magnitude. Feature scaling (StandardScaler/MinMaxScaler) is mandatory.")

# TASK 4 — Heuristic Baseline Segmentation
# Define heuristic baseline segments:
# Cluster 0 (Power Listeners): Daily_Listening_Mins > 100 AND Monthly_Fee_USD > 0
# Cluster 1 (Casual Listeners): All remaining users

df_merge["cluster"]=np.where(
    (df_merge["Daily_Listening_Mins"]>100) &
    (df_merge["Monthly_Fee_USD"]>0),
    0,1)
cluster_0=(df_merge["cluster"]==0).sum()
cluster_1=(df_merge["cluster"]==1).sum()
total_count=len(df_merge)
pct1=(cluster_0/total_count)*100
pct2=(cluster_1/total_count)*100
print("Heuristic Segment Counts:")
print(f"Cluster 0 (Power Listeners)  : {cluster_0} users ({pct1}%)")
print(f"Cluster 1 (Casual Listeners) : {cluster_1} users ({pct2}%)")

df_mean=df_merge.groupby("cluster")[["Daily_Listening_Mins","Playlists_Created","Skip_Ratio","Podcast_Listening_Pct","Account_Age_Months"]].mean()
print(df_mean)


print("=" * 90)

print(
    f"{'FEATURE':<25}"
    f"{'SUPERVISED LEARNING':<35}"
    f"{'UNSUPERVISED LEARNING'}"
)

print("=" * 90)

print(
    f"{'Input Data':<25}"
    f"{'Features (X) + Target (y)':<35}"
    f"{'Features (X) Only'}"
)

print(
    f"{'Primary Goal':<25}"
    f"{'Predict Target Outcome':<35}"
    f"{'Discover Latent Clusters/Patterns'}"
)

print(
    f"{'Evaluation Metric':<25}"
    f"{'Accuracy, RMSE, F1-Score':<35}"
    f"{'Silhouette Score, Inertia'}"
)

print(
    f"{'Common Algorithms':<25}"
    f"{'Linear Reg, Decision Trees':<35}"
    f"{'K-Means, DBSCAN, Agglomerative'}"
)

print("=" * 90)

# FINAL EXPECTED OUTPUT
# ---------------------
print("========== CUSTOMER BEHAVIOR UNSUPERVISED CLUSTERING ==========")

print("\nMaster Dataset Records     :",df_merge.shape[0])
print("Total Input Features       :",df_merge.drop(columns=["User_ID","Device_ID","App_Version_Code"]).shape[1])
print("Target Vector Status       : None (Unsupervised Learning)")

print("\nFeature Variance & Scale Summary:")
print(f"- Largest Scale Feature    : Daily_Listening_Mins ({df_merge["Daily_Listening_Mins"].min()} - {df_merge["Daily_Listening_Mins"].max()}) Mins")
print(f"- Smallest Scale Feature   : Skip_Ratio ({df_merge["Skip_Ratio"].min()} - {df_merge["Skip_Ratio"].max()}) Ratio")
print("- Normalization Requirement: MANDATORY (Distance metrics sensitive to feature magnitude")

print("\nHeuristic Segmentation Results:")
power = df_merge[df_merge["cluster"] == 0]
casual = df_merge[df_merge["cluster"] == 1]
print(f"- Cluster 0 (Power Users)  : {cluster_0} Users | Mean Listening = {power["Daily_Listening_Mins"].mean()} mins | Mean Skips = {round(power["Skip_Ratio"].mean(),3)}")
print(f"- Cluster 1 (Casual Users) : {cluster_1} Users | Mean Listening = {casual["Daily_Listening_Mins"].mean()} mins  | Mean Skips = {round(casual["Skip_Ratio"].mean(),3)}")

print("\nConclusion:")
print("In the absence of ground-truth target labels, multi-table clustering isolates distinct user behavior archetypes using spatial distance metrics. Feature scaling ensures balanced feature contributions during geometric clustering.")
