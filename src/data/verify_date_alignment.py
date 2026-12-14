
from pathlib import Path
import inspect
import h5py
import numpy as np
import breizhcrops as bzh

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
H5_PATH = DATA_DIR / "2017" / "L2A" / "frh01.h5"

# Load dataset
dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False
)

# Select the same field
TARGET_ID = 2108459
matching = dataset.index[
    dataset.index["id"].astype(int) == TARGET_ID
]

if matching.empty:
    raise ValueError(f"Field {TARGET_ID} not found.")

row = matching.iloc[0]

# Read raw HDF5 observations
with h5py.File(H5_PATH, "r") as f:
    raw = np.asarray(f[str(row["path"])])

# Apply the actual dataset transformation
transformed = dataset.transform(raw)

print("\n========== TRANSFORMATION SOURCE ==========")

try:
    print(inspect.getsource(dataset.transform))
except Exception as e:
    print("Source inspection error:", e)

print("\n========== TRANSFORMATION CLOSURE ==========")

closure = dataset.transform.__closure__

if closure:
    for variable, cell in zip(
        dataset.transform.__code__.co_freevars,
        closure
    ):
        try:
            print(variable, "=", repr(cell.cell_contents))
        except ValueError:
            print(variable, "= unavailable")
else:
    print("No closure variables.")

print("\n========== TRANSFORMATION DETAILS ==========")

print("Transform module:", dataset.transform.__module__)
print("Transform source file:", inspect.getsourcefile(dataset.transform))
print("Transform source line:", inspect.getsourcelines(dataset.transform)[1])

print("\n========== SHAPE COMPARISON ==========")

print("Raw HDF5 shape:", raw.shape)
print("Transformed shape:", np.asarray(transformed).shape)

# Load package sample
sample, label, field_id = dataset[
    dataset.index.index.get_loc(row.name)
]

print("BreizhCrops sample shape:", tuple(sample.shape))

print("\n========== RAW COLUMN STATISTICS ==========")

print("Raw columns:", raw.shape[1])

for col in range(raw.shape[1]):
    values = raw[:, col]
    print(
        f"Column {col}: "
        f"NaNs={np.isnan(values).sum()}, "
        f"min={np.nanmin(values)}, "
        f"max={np.nanmax(values)}"
    )

print("\n========== FINAL ==========")
print("Field ID:", int(field_id))
print("Class ID:", int(label.item()))
print("Inspection completed.")
