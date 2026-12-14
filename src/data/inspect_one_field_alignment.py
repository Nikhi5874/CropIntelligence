
from pathlib import Path
import h5py
import pandas as pd
import breizhcrops as bzh

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False,
)

# Inspect one field only.
sample, label, field_id = dataset[0]

field_id = int(field_id)
sequence = sample.detach().cpu().numpy()

print("Field ID:", field_id)
print("Class ID:", int(label.item()))
print("Dataset sequence shape:", sequence.shape)

# Find the matching field in HDF5.
with h5py.File(H5_PATH, "r") as f:
    found = []

    def find_field(name, obj):
        if (
            isinstance(obj, h5py.Dataset)
            and name.split("/")[-1] == f"{field_id}.csv"
        ):
            found.append(name)

    f.visititems(find_field)

    if not found:
        raise RuntimeError(f"Field {field_id} not found in HDF5.")

    raw = f[found[0]][:]

print("HDF5 path:", found[0])
print("HDF5 shape:", raw.shape)

dates = pd.to_datetime(raw[:, 0], unit="ns")

print("\nFirst five acquisition dates:")
print(dates[:5].tolist())

print("\nLast five acquisition dates:")
print(dates[-5:].tolist())

print("\nDataset observations:", len(sequence))
print("HDF5 observations:", len(raw))
print("Date sequence sorted:", dates.is_monotonic_increasing)
