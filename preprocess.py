import pandas as pd
from pathlib import Path

# 1. Load the original dataset
DATASET_PATH = Path("dataset/weather.csv")

df = pd.read_csv(DATASET_PATH)

print("Original dataset shape:", df.shape)

# 2. Remove rows without a target value
# We cannot train a supervised model without RainTomorrow.
df = df.dropna(subset=["RainTomorrow"]).copy()

print("After removing missing targets:", df.shape)

# 3. Extract useful information from Date
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# The original Date column is no longer needed.
df = df.drop(columns=["Date"])

# 4. Separate features and target
X = df.drop(columns=["RainTomorrow", "RISK_MM"], errors="ignore")
y = df["RainTomorrow"].map({"No": 0, "Yes": 1})

# 5. Verify the results
print("\n========== PREPROCESSING CHECK ==========")

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nMissing target values:", y.isnull().sum())

print("\nFeature columns:")
print(X.columns.tolist())

print("\nPreprocessing preparation completed!")
