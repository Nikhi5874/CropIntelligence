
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
    group = f["data"]["BreizhCrops"]

    field_id = next(
        name for name in group.keys()
        if isinstance(group[name], h5py.Dataset)
    )

    data = group[field_id][:]

print("Field:", field_id)
print("Shape:", data.shape)

dates = pd.to_datetime(data[:, 0], unit="ns")

print("\nColumn mapping:")
print("Column 0: Acquisition timestamp")

bands = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12"
]

for i, band in enumerate(bands, start=1):
    print(f"Column {i}: {band}")

print("\nRemaining columns: 11, 12, 13")

print("\nFirst 5 observations:")
print(pd.DataFrame(
    data[:5],
    columns=["timestamp"] + bands + ["extra_1", "extra_2", "extra_3"]
).to_string(index=False))

print("\nExtra column statistics:")
for i in range(11, 14):
    print(
        f"Column {i}:",
        "min =", np.nanmin(data[:, i]),
        "max =", np.nanmax(data[:, i]),
        "unique sample =", np.unique(data[:, i])[:10]
    )

print("\nDate range:", dates.min(), "to", dates.max())
