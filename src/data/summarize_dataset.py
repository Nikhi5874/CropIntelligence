
from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "breizhcrops"
)

print("\nBREIZHCROPS DATASET SUMMARY")
print("=" * 55)

for file in sorted(DATA_DIR.glob("*_index.csv")):
    df = pd.read_csv(file)

    print(f"\nRegion: {file.stem}")
    print("Total records:", len(df))
    print("Columns:", list(df.columns))

    if "CODE_CULTU" in df.columns:
        print("\nCrop distribution:")
        print(df["CODE_CULTU"].value_counts())

mapping_file = DATA_DIR / "classmapping.csv"

if mapping_file.exists():
    mapping = pd.read_csv(mapping_file)

    print("\nCROP CLASS MAPPING")
    print("=" * 55)
    print(mapping.to_string(index=False))
else:
    print("\nClass mapping file not found.")
