import pandas as pd
from pathlib import Path

# 1. Define dataset path
DATASET_PATH = Path("dataset/weather.csv")

# 2. Check if dataset exists
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

# 3. Load dataset
df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET LOADED SUCCESSFULLY ==========")

# 4. Display dataset dimensions
print("\n1. DATASET SHAPE")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 5. Display first five observations
print("\n2. FIRST FIVE ROWS")
print(df.head())

# 6. Display last five observations
print("\n3. LAST FIVE ROWS")
print(df.tail())

# 7. Display column names
print("\n4. COLUMN NAMES")
print(df.columns.tolist())

# 8. Display data types and non-null counts
print("\n5. DATASET INFORMATION")
df.info()

# 9. Display statistical summary
print("\n6. STATISTICAL SUMMARY")
print(df.describe())

# 10. Count missing values
print("\n7. MISSING VALUES")
print(df.isnull().sum())

# 11. Check duplicate observations
print("\n8. DUPLICATE ROWS")
print(df.duplicated().sum())

# 12. Inspect prediction target
if "RainTomorrow" in df.columns:
    print("\n9. TARGET VARIABLE DISTRIBUTION")
    print(df["RainTomorrow"].value_counts(dropna=False))

    print("\nTARGET PERCENTAGES")
    print(
        df["RainTomorrow"]
        .value_counts(normalize=True, dropna=False) * 100
    )
else:
    print("\nRainTomorrow column not found!")

print("\n========== INSPECTION COMPLETED ==========")
