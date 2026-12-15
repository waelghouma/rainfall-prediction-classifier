from pathlib import Path
import shutil
import kagglehub

# Step 1: Download dataset from Kaggle
print("Downloading weather dataset...")

path = kagglehub.dataset_download(
    "jsphyg/weather-dataset-rattle-package"
)

print("Download completed!")
print("Original location:", path)

# Step 2: Locate CSV files
downloaded_files = list(
    Path(path).rglob("*.csv")
)

if not downloaded_files:
    raise FileNotFoundError(
        "No CSV file found in downloaded dataset."
    )

# Step 3: Create local dataset folder
dataset_dir = Path("dataset")
dataset_dir.mkdir(exist_ok=True)

# Step 4: Copy dataset into our project
source_file = downloaded_files[0]
destination = dataset_dir / "weather.csv"

shutil.copy2(source_file, destination)

print("\nDataset copied successfully!")
print("Local location:", destination)
print("File size:", round(destination.stat().st_size / (1024 * 1024), 2), "MB")
