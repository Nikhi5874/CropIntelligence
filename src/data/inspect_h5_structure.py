
from pathlib import Path
import h5py

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR / "data" / "raw"
    / "breizhcrops_official" / "2017"
    / "L2A" / "frh01.h5"
)

def inspect_group(group, indent=0):
    for name, item in group.items():
        prefix = " " * indent

        if isinstance(item, h5py.Group):
            print(f"{prefix}GROUP: {name}")
            inspect_group(item, indent + 4)
        else:
            print(f"{prefix}DATASET: {name}")
            print(f"{prefix}  Shape: {item.shape}")
            print(f"{prefix}  Dtype: {item.dtype}")

with h5py.File(H5_PATH, "r") as f:
    inspect_group(f)
