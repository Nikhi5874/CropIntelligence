
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops"

index_file = DATA_DIR / "frh01_index.csv"

df = pd.read_csv(index_file)

print("CHECKING SATELLITE CSV FILES")
print("-" * 50)

for _, row in df.head(5).iterrows():
    dataset_path = Path(str(row["path"]))

    # Check the original path and a possible local data-directory path
    possible_paths = [
        dataset_path,
        DATA_DIR / dataset_path.relative_to("/data/BreizhCrops/L2A_img")
        if str(dataset_path).startswith("/data/BreizhCrops/L2A_img/")
        else DATA_DIR / dataset_path.name
    ]

    print("\nField ID:", row["id"])
    print("Dataset path:", row["path"])

    for candidate in possible_paths:
        print("Checking:", candidate)
        print("Exists:", candidate.exists())
