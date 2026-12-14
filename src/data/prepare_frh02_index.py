
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

OLD_INDEX = (
    PROJECT_DIR / "data/raw/breizhcrops/frh02_index.csv"
)

CLASS_MAPPING = (
    PROJECT_DIR / "data/raw/breizhcrops_official/classmapping.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data/raw/breizhcrops_official/2017/L2A"
)

OUTPUT_FILE = OUTPUT_DIR / "frh02.csv"

# Load source files
df = pd.read_csv(OLD_INDEX)
mapping = pd.read_csv(CLASS_MAPPING)

# Normalize crop codes
df["CODE_CULTU"] = df["CODE_CULTU"].astype(str).str.strip()
mapping["code"] = mapping["code"].astype(str).str.strip()

# Map crop codes to official class information
df = df.merge(
    mapping[["id", "classname", "code"]],
    left_on="CODE_CULTU",
    right_on="code",
    how="left",
    validate="many_to_one"
)

# Keep only RF06's six classes
selected_classes = [
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "permanent meadows",
    "temporary meadows",
]

df = df[df["classname"].isin(selected_classes)].copy()

# Build official-style index
df["meanCLD"] = pd.NA
df["region"] = "frh02"

df = df.rename(columns={
    "id_x": "id",
    "id_y": "classid",
})

# Reconstruct the official column order
df = df[
    [
        "idx",
        "meanCLD",
        "id",
        "CODE_CULTU",
        "path",
        "sequencelength",
        "classid",
        "classname",
        "region",
    ]
]

# Preserve integer types where possible
df["idx"] = df["idx"].astype(int)
df["id"] = df["id"].astype(int)
df["classid"] = df["classid"].astype(int)
df["sequencelength"] = df["sequencelength"].astype(int)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Do not overwrite an existing index
if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_FILE}"
    )

df.to_csv(OUTPUT_FILE, index=False)

print("=" * 60)
print("FRH02 INDEX PREPARATION COMPLETED")
print("=" * 60)
print("Output:", OUTPUT_FILE)
print("Selected fields:", len(df))
print("\nClass distribution:")
print(df["classname"].value_counts().sort_index())
print("\nUnmapped crop codes:")
print(
    pd.read_csv(OLD_INDEX)["CODE_CULTU"]
    .loc[lambda x: ~x.isin(mapping["code"])]
    .value_counts()
)
print("\nFirst five rows:")
print(df.head().to_string(index=False))
