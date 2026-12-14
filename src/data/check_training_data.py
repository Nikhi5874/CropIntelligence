
from pathlib import Path
import breizhcrops as bzh

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False
)

df = dataset.index

print("\n===== TRAINING DATA SUMMARY =====")
print("Dataset length:", len(dataset))
print("Index length:", len(df))

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nCrop distribution:")
print(df["classname"].value_counts())

print("\nClass mapping:")
print(dataset.mapping)

print("\nTRAINING DATA CHECK COMPLETED")
