
from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "breizhcrops"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parents[2]
    / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

mapping = pd.read_csv(DATA_DIR / "classmapping.csv")

mapping.to_csv(
    OUTPUT_DIR / "crop_class_mapping.csv",
    index=False
)

print("Crop mapping exported successfully!")
print("\nComplete crop class mapping:")
print(mapping.to_string(index=False))

print("\nSaved to reports/crop_class_mapping.csv")
