
from pathlib import Path
import h5py
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR / "data" / "raw"
    / "breizhcrops_official" / "2017"
    / "L2A" / "frh01.h5"
)

columns_to_check = [11, 12, 13]
stats = {i: [] for i in columns_to_check}

with h5py.File(H5_PATH, "r") as f:

    def inspect(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
            if obj.shape[1] == 14:
                data = obj[:, columns_to_check]

                for j, col in enumerate(columns_to_check):
                    stats[col].append(data[:, j])

    f.visititems(inspect)

for col, arrays in stats.items():
    values = np.concatenate(arrays)

    print(f"\nColumn {col}")
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Unique count:", np.unique(values).size)
    print("Sample values:", np.unique(values)[:15])
