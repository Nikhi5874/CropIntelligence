
from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data" / "raw" / "breizhcrops"
)

for file in sorted(DATA_DIR.glob("*_index.csv")):

    df = pd.read_csv(file)

    print("\n" + "=" * 65)
    print("REGION:", file.name)
    print("SHAPE:", df.shape)

    print("\nCOLUMN NAMES:")
    print(df.columns.tolist())

    print("\nFIRST 5 RECORDS:")
    print(df.head().to_string(index=False))

    print("\nMISSING VALUES:")
    print(df.isnull().sum())

print("\nSATELLITE DATA PATH INSPECTION")

file = DATA_DIR / "frh01_index.csv"
df = pd.read_csv(file)

print("\nFirst 5 satellite paths:")
print(df[["id", "CODE_CULTU", "path", "sequencelength"]].head().to_string(index=False))

print("\nSequence length statistics:")
print(df["sequencelength"].describe())


print("\nACTUAL SATELLITE FILE PATHS")

file = DATA_DIR / "frh01_index.csv"
df = pd.read_csv(file)

for i, row in df.head(5).iterrows():
    print(f"\nRecord {i + 1}")
    print("Field ID:", row["id"])
    print("Crop code:", row["CODE_CULTU"])
    print("Satellite path:", row["path"])
    print("Sequence length:", row["sequencelength"])
