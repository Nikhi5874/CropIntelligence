
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "breizhcrops"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Official BreizhCrops metadata URLs
BASE_URL = "https://breizhcrops.s3.eu-central-1.amazonaws.com"

FILES = {
    "frh01_index.csv": f"{BASE_URL}/2017/L2A/frh01.csv",
    "frh02_index.csv": f"{BASE_URL}/2017/L2A/frh02.csv",
    "frh03_index.csv": f"{BASE_URL}/2017/L2A/frh03.csv",
    "frh04_index.csv": f"{BASE_URL}/2017/L2A/frh04.csv",
    "classmapping.csv": f"{BASE_URL}/classmapping.csv",
}

print("Downloading BreizhCrops metadata...")

for filename, url in FILES.items():
    destination = DATA_DIR / filename

    if not destination.exists():
        print(f"Downloading {filename}...")
        urlretrieve(url, destination)
    else:
        print(f"Already available: {filename}")

print("\nMetadata download completed.")

# Inspect each regional index
for filename in FILES:
    if not filename.endswith("_index.csv"):
        continue

    file_path = DATA_DIR / filename
    df = pd.read_csv(file_path)

    print("\n" + "=" * 50)
    print("REGION:", filename)
    print("Number of records:", len(df))
    print("Available columns:", list(df.columns))

    if "CODE_CULTU" in df.columns:
        print("\nCrop code distribution:")
        print(df["CODE_CULTU"].value_counts().head(10))

print("\nDATASET INSPECTION COMPLETED!")
