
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

print("\n===== CROP CLASS MAPPING =====")
print(dataset.mapping.to_string())

print("\n===== CLASS INFORMATION =====")
print("Number of classes:", dataset.nclasses)
print("Class IDs:", dataset.classes)
print("Class names:", dataset.classname)

print("\n===== AVAILABLE TRAINING LABELS =====")
print(
    dataset.index[
        ["CODE_CULTU", "classid", "classname"]
    ].drop_duplicates()
    .sort_values(["classid", "CODE_CULTU"])
    .to_string(index=False)
)

print("\n===== CLASS DISTRIBUTION =====")
print(dataset.index["classname"].value_counts())

print("\nCLASS MAPPING INSPECTION COMPLETE")
