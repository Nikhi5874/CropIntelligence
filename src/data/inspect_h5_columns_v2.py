
from pathlib import Path
import h5py
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR / "data" / "raw"
    / "breizhcrops_official" / "2017"
    / "L2A" / "frh01.h5"
)

with h5py.File(H5_PATH, "r") as f:

    print("HDF5 structure:")

    datasets = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(name, obj.shape, obj.dtype)

            if obj.ndim == 2 and obj.shape[1] == 14:
                datasets.append(name)

    f.visititems(visitor)

    if not datasets:
        raise RuntimeError("No matching 14-column datasets found.")

    selected_path = datasets[0]
    data = f[selected_path][:]

print("\nSelected dataset:", selected_path)
print("Shape:", data.shape)

columns = [
    "timestamp",
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "extra_1", "extra_2", "extra_3"
]

df = pd.DataFrame(data, columns=columns)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], unit="ns", errors="coerce"
)

print("\nFirst five observations:")
print(df.head().to_string(index=False))

print("\nExtra column statistics:")
print(df[["extra_1", "extra_2", "extra_3"]].describe())

print("\nUnique values in extra columns:")
for col in ["extra_1", "extra_2", "extra_3"]:
    print(col, df[col].unique()[:15])

print("\nDate range:")
print(df["timestamp"].min(), "to", df["timestamp"].max())
