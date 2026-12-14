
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

print("\nDATASET INFORMATION")
print("Total records:", len(dataset))
print("Index records:", len(dataset.index))

print("\nINDEX COLUMNS")
print(dataset.index.columns.tolist())

print("\nCLASS MAPPING")
print(dataset.mapping)

print("\nINDEX SAMPLE")
print(dataset.index.head(5).to_string())

print("\nCLASS DISTRIBUTION")
if "classname" in dataset.index.columns:
    print(dataset.index["classname"].value_counts())
else:
    print("No classname column. We need to inspect the mapping.")
