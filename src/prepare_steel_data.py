
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "data/steel_industry/Steel_industry_data.csv"

df = pd.read_csv(file_path)

print("=" * 50)
print("ORIGINAL DATASET")
print("=" * 50)

print("Dataset shape:", df.shape)


# ==========================================
# 2. CONVERT DATE TO DATETIME
# ==========================================

df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y %H:%M"
)

# Extract hour of the day
df["hour"] = df["date"].dt.hour

# Extract day of the week
df["day_of_week"] = df["date"].dt.day_name()

# Extract month
df["month"] = df["date"].dt.month

# Identify weekday or weekend
df["is_weekend"] = (
    df["date"].dt.day_of_week >= 5
).astype(int)


# ==========================================
# 3. CREATE POWER FACTOR RATIO
# ==========================================

# Replace division by zero with NaN
df["Power Factor Ratio"] = np.where(
    df["Lagging_Current_Power_Factor"] == 0,
    np.nan,
    df["Leading_Current_Power_Factor"]
    / df["Lagging_Current_Power_Factor"]
)


# ==========================================
# 4. REMOVE UNNECESSARY COLUMNS
# ==========================================

# CO2 is removed because it has extremely
# high correlation with the target Usage_kWh.

df = df.drop(
    columns=[
        "date",
        "CO2(tCO2)",
        "WeekStatus",
        "Day_of_week"
    ]
)


# ==========================================
# 5. DEFINE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Usage_kWh"])

y = df["Usage_kWh"]

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())

print("\nTARGET COLUMN:")
print(y.name)

print("\nTOTAL FEATURES:", X.shape[1])


# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 7. SAVE PREPARED DATA
# ==========================================

output_folder = "data/steel_industry"

# Save complete features and target
X.to_csv(
    f"{output_folder}/features.csv",
    index=False
)

y.to_csv(
    f"{output_folder}/target.csv",
    index=False
)

# Save training and testing features
X_train.to_csv(
    f"{output_folder}/X_train.csv",
    index=False
)

X_test.to_csv(
    f"{output_folder}/X_test.csv",
    index=False
)

# Save training and testing targets
y_train.to_csv(
    f"{output_folder}/y_train.csv",
    index=False
)

y_test.to_csv(
    f"{output_folder}/y_test.csv",
    index=False
)


# ==========================================
# 8. DISPLAY FINAL INFORMATION
# ==========================================

print("\n" + "=" * 50)
print("TRAIN-TEST SPLIT RESULTS")
print("=" * 50)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTRAINING TARGET:", y_train.shape)
print("TESTING TARGET:", y_test.shape)

print("\nMISSING VALUES IN FEATURES:")
print(X.isnull().sum())

print("\nMISSING VALUES IN TARGET:")
print(y.isnull().sum())

print("\n" + "=" * 50)
print("DATA PREPARATION COMPLETED SUCCESSFULLY!")
print("=" * 50)
