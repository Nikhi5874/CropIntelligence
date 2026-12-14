
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR / "data" / "raw"
    / "breizhcrops_official" / "2017"
    / "L2A" / "frh01.h5"
)

with h5py.File(H5_PATH, "r") as f:
    first_dataset = None

    def find_first(name, obj):
        global first_dataset
        if first_dataset is None and isinstance(obj, h5py.Dataset):
            first_dataset = obj

    f.visititems(find_first)

    data = first_dataset[:]

print("Dataset shape:", data.shape)

df = pd.DataFrame(data)
print("\nColumn statistics:")
print(df.describe().T)

print("\nFirst 5 values of column 0:")
print(data[:5, 0])

print("\nConvert column 0 to dates:")
dates = pd.to_datetime(data[:, 0], unit="ns", errors="coerce")
print(dates[:10])

print("\nDate range:")
print("Minimum:", dates.min())
print("Maximum:", dates.max())
