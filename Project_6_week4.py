import pandas as pd
import numpy as np

listings_data = {
    'Property_ID': [f'PROP_{100+i}' for i in range(50)],
    'Neighborhood_ID': [f'NGH_{(i%5)+1}' for i in range(50)],
    'Area_SqFt': [2500, 1200, 4000, 1800, 3200, 950, 2800, 1500, 4500, 2100, 3100, 1300, 4200, 1900, 3300, 1000, 4600, 1600, 3400, 2200, 2900, 1400, 4100, 2000, 3500, 1100, 4700, 1700, 3600, 2300, 3000, 1250, 4300, 1850, 3250, 1050, 4400, 1650, 3350, 2150, 2850, 1350, 3950, 1750, 3450, 1150, 4800, 1550, 3700, 2250],
    'Bedrooms': [4, 2, 5, 3, 4, 1, 4, 2, 5, 3, 4, 2, 5, 3, 4, 1, 5, 2, 4, 3, 4, 2, 5, 3, 4, 1, 5, 2, 4, 3, 4, 2, 5, 3, 4, 1, 5, 2, 4, 3, 4, 2, 5, 3, 4, 1, 5, 2, 4, 3],
    'Building_Age_Yrs': [8, 25, 2, 15, 5, 30, 10, 18, 1, 12, 6, 22, 3, 14, 4, 28, 1, 16, 5, 11, 9, 20, 2, 13, 4, 26, 1, 17, 3, 10, 7, 24, 2, 15, 5, 29, 1, 18, 4, 12, 8, 21, 3, 16, 5, 27, 1, 19, 3, 11],
    'Price_USD_M': [1.25, 0.42, 2.85, 0.68, 1.95, 0.29, 1.40, 0.55, 3.20, 0.92, 1.80, 0.48, 2.95, 0.72, 1.90, 0.32, 3.35, 0.58, 2.05, 0.98, 1.48, 0.51, 2.88, 0.78, 2.15, 0.35, 3.45, 0.62, 2.25, 1.05, 1.65, 0.45, 3.05, 0.70, 1.98, 0.31, 3.15, 0.60, 2.10, 0.95, 1.42, 0.49, 2.75, 0.65, 2.20, 0.38, 3.50, 0.56, 2.30, 1.02]
}

neighborhood_data = {
    'Neighborhood_ID': [f'NGH_{i}' for i in range(1, 6)],
    'Distance_City_KM': [2.5, 18.0, 5.0, 12.0, 1.2],
    'School_Rating': [9.2, 5.5, 8.8, 6.8, 9.6],
    'Crime_Index': [12.0, 45.0, 18.0, 32.0, 8.5]
}

macro_data = {
    'Property_ID': [f'PROP_{100+i}' for i in range(50)],
    'Interest_Rate_Pct': [6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.8, 6.8, 6.8, 6.8, 6.8, 6.8, 6.8, 6.8, 6.8, 6.8, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4],
    'Property_Tax_Rate': [0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.013, 0.013, 0.013, 0.013, 0.013, 0.013, 0.013, 0.013, 0.013, 0.013]
}

df_listings = pd.DataFrame(listings_data)
df_neighborhood = pd.DataFrame(neighborhood_data)
df_macro = pd.DataFrame(macro_data)

# TASK 1 — Multi-Source Relational Data Merging
# Merge df_listings, df_neighborhood, and df_macro using primary/foreign key joins
#  (Property_ID, Neighborhood_ID).
df_merged=pd.merge(df_listings,df_neighborhood,on="Neighborhood_ID",how="left")
df_merged=pd.merge(df_merged,df_macro,on="Property_ID",how="left")
print(df_merged.head(5))

# TASK 2 — Supervised Paradigm Verification
# Verify dataset shape, column names, and confirm target type (Continuous Numerical vs. Discrete).
y=df_merged["Price_USD_M"]
print("Total Records          : ",df_merged.shape[0])
print("Total Combined Columns : ",df_merged.shape[1])
print("Target Variable        : ",y.name)
print("Target Data Type       : ",y.dtype)
print("Supervised Paradigm    : Regression (Continuous Target)")

# TASK 3 — Feature Space & Target Structuring
# Extract Feature Matrix (X) and Target Vector (y). Exclude non-predictive identifiers (Property_ID, Neighborhood_ID).
X=df_merged.drop(columns=["Property_ID","Neighborhood_ID","Price_USD_M"])
y=df_merged["Price_USD_M"]
print("Features (X) Columns:")
for col in X.columns:
  print(col)
print("\nTarget (y):\n",y.name)


# TASK 4 — Pearson Correlation Matrix Analysis
# Compute Pearson correlation coefficients of all numeric features relative to Price_USD_M.
corr_matrix=df_merged.corr(numeric_only=True)
price_corr=corr_matrix["Price_USD_M"].drop("Price_USD_M")
print("Pearson Correlation with Price_USD_M:")
for feature,correlation in price_corr.items():
  print(f"{feature:<25}: {correlation:+.3f}")
strong_positive=price_corr.idxmax()
positive_value=price_corr.max()
strong_negative=price_corr.idxmin()
negative_value=price_corr.min()
print(f"\nStrongest Positive Feature : "
f"{strong_positive}  ({positive_value:+.3f})")
print(f"Strongest Negative Feature : "
f"{strong_negative}  ({negative_value:+.3f})")


# TASK 5 — Sub-Group Property Valuation Metrics
# Group dataset into High Value (> $1.5M) and Moderate Value (<= $1.5M) properties.
# Compute mean Area_SqFt, Distance_City_KM, and School_Rating.
df_merged["Value_Group"]=np.where(df_merged["Price_USD_M"]>1.5,"High Value","Moderate Value")
grouped_data=df_merged.groupby("Value_Group").agg(
    Total_Properties=("Property_ID","count"),
    Mean_Area_SqFt=("Area_SqFt","mean"),
    Mean_Distance_KM=("Distance_City_KM","mean"),
    Mean_School_Rating=("School_Rating","mean")
)
print("High Value Properties (> $1.5M):")
high=grouped_data.loc["High Value"]
print(f"- Total Properties   : {high['Total_Properties']:.0f}")
print(f"- Mean Area          : {high["Mean_Area_SqFt"]:,.2f} SqFt")
print(f"- Mean Distance      : {high['Mean_Distance_KM']:.2f} KM")
print(f"- Mean School Rating : {high['Mean_School_Rating']:.2f}")

print("\nModerate Value Properties (<= $1.5M):")
moderate = grouped_data.loc["Moderate Value"]
print(f"- Total Properties   : {moderate['Total_Properties']:.0f}")
print(f"- Mean Area          : {moderate['Mean_Area_SqFt']:,.2f} SqFt")
print(f"- Mean Distance      : {moderate['Mean_Distance_KM']:.2f} KM")
print(f"- Mean School Rating : {moderate['Mean_School_Rating']:.2f}")

# TASK 6 — Algorithm Selection Guide
# Provide algorithm mapping for continuous regression modeling with trade-offs.
print("REGRESSION ALGORITHM MAP:")
print("1. Linear Regression    : Baseline linear relationship mapping; fast and interpretable.")
print("2. Ridge / Lasso        : Handles multicollinearity between Area_SqFt and Bedrooms.")
print("3. Decision Tree Regressor : Captures non-linear local neighborhood threshold effects.")

print("========== COMMERCIAL PROPERTY REGRESSION ANALYSIS ==========")

print("\nMaster Dataset Records     : ",df_merged.shape[0])
print("Total Feature Attributes   : ",X.shape[1])
print("Supervised Paradigm        : Regression (Continuous Target)")

print("\nTarget Metrics (Price_USD_M):")
print("- Minimum Price            : $",df_merged["Price_USD_M"].min(),"M")
print("- Maximum Price            : $",df_merged["Price_USD_M"].max(),"M")
print("- Mean Price               : $",df_merged["Price_USD_M"].mean(),"M")

print("\nKey Feature Correlations:")
print("- Top Positive Predictor   : ",f"{strong_positive}  ({positive_value:+.3f})")
print("- Top Negative Predictor   : ",f"{strong_negative}  ({negative_value:+.3f})")

print("\nValuation Sub-Group Profiling:")

print(f"\n- High Value (> $1.5M)     : Mean Area = {high["Mean_Area_SqFt"]:,.2f} SqFt | Mean Distance = {high["Mean_Distance_KM"]:.2f} KM | Mean School Rating = {moderate["Mean_School_Rating"]:.2f}")
print(f"- Moderate Value (<= $1.5M): Mean Area = {moderate["Mean_Area_SqFt"]:,.2f} SqFt | Mean Distance = {moderate["Mean_Distance_KM"]:.2f} KM | Mean School Rating = {moderate["Mean_School_Rating"]:.2f}")

print("\nConclusion:")
print("Multi-table integration confirms property prices are strongly driven by continuous physical attributes (Area) and spatial neighborhood metrics (Distance/School Rating). Linear and Regularized Regression models are optimal candidate baselines.")


