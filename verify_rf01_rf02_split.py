
from pathlib import Path
import numpy as np
import pandas as pd
import breizhcrops as bzh
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "breizhcrops_official"
MANIFEST = ROOT / "reports" / "rf02_split_manifest.csv"

CLASS_IDS = [0, 1, 2, 3, 7, 8]

print("Loading BreizhCrops dataset...")

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False
)

index = pd.read_csv(dataset.indexfile)

print("Dataset records:", len(dataset))

y_list = []
groups_list = []

print("Checking field IDs and labels...")

for i in range(len(dataset)):
    _, label, field_id = dataset[i]

    label = int(label.item())
    field_id = int(field_id)

    if field_id != int(index.iloc[i]["id"]):
        raise ValueError(f"Field mismatch at row {i}")

    if label != int(index.iloc[i]["classid"]):
        raise ValueError(f"Label mismatch at row {i}")

    if label in CLASS_IDS:
        y_list.append(label)
        groups_list.append(field_id)

    if (i + 1) % 20000 == 0:
        print(f"Processed {i + 1}/{len(dataset)}")

y = np.asarray(y_list, dtype=np.int64)
groups = np.asarray(groups_list, dtype=np.int64)

print("Reconstructing RF-01 split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(np.zeros((len(y), 1)), y, groups)
)

rf01_test_ids = set(groups[test_idx].tolist())

print("Reading RF-02 manifest...")

manifest = pd.read_csv(MANIFEST)

rf02_test_ids = set(
    manifest.loc[
        manifest["split"] == "test", "field_id"
    ].astype(int).tolist()
)

print("\n----- SPLIT COMPARISON -----")

print("RF-01 test fields:", len(rf01_test_ids))
print("RF-02 test fields:", len(rf02_test_ids))
print("Common test fields:", len(rf01_test_ids & rf02_test_ids))
print("Only in RF-01:", len(rf01_test_ids - rf02_test_ids))
print("Only in RF-02:", len(rf02_test_ids - rf01_test_ids))

print("\nEXACT TEST SPLIT MATCH:",
      rf01_test_ids == rf02_test_ids)

print("\nVerification completed.")
