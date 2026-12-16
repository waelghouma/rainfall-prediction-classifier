import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
DATASET_PATH = Path("dataset/weather.csv")
df = pd.read_csv(DATASET_PATH)

# General plotting style
sns.set_theme(style="whitegrid")

print("Starting Exploratory Data Analysis...")
print(f"Dataset shape: {df.shape}")

# --------------------------------------------------
# 1. RainTomorrow distribution
# --------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="RainTomorrow",
    order=["No", "Yes"]
)

plt.title("Rain Tomorrow Distribution")
plt.xlabel("Will it rain tomorrow?")
plt.ylabel("Number of observations")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 2. Missing values
# --------------------------------------------------

missing_percent = (
    df.isnull().mean() * 100
).sort_values(ascending=False)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=missing_percent.values,
    y=missing_percent.index
)

plt.title("Missing Values by Column (%)")
plt.xlabel("Missing values (%)")
plt.ylabel("Column")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 3. Rainfall distribution
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Rainfall",
    bins=50,
    kde=True
)

# Limit the display to the 99th percentile
plt.xlim(0, df["Rainfall"].quantile(0.99))

plt.title("Rainfall Distribution (up to 99th percentile)")
plt.xlabel("Rainfall (mm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 4. Temperature distributions
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="MinTemp",
    color="blue",
    label="Minimum Temperature",
    kde=True,
    alpha=0.4
)

sns.histplot(
    data=df,
    x="MaxTemp",
    color="red",
    label="Maximum Temperature",
    kde=True,
    alpha=0.4
)

plt.title("Minimum and Maximum Temperature Distributions")
plt.xlabel("Temperature (°C)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 5. RainToday vs RainTomorrow
# --------------------------------------------------

rain_relationship = pd.crosstab(
    df["RainToday"],
    df["RainTomorrow"],
    normalize="index"
) * 100

print("\nRainToday vs RainTomorrow (%):")
print(rain_relationship)

rain_relationship.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Relationship Between Rain Today and Rain Tomorrow")
plt.xlabel("Did it rain today?")
plt.ylabel("Percentage (%)")
plt.legend(title="Rain Tomorrow")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
