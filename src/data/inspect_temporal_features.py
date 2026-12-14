
from pathlib import Path

import breizhcrops as bzh
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"

dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=False,
    preload_ram=False
)

print("Dataset records:", len(dataset))

sample, label, field_id = dataset[0]

# Convert tensor to NumPy
X = sample.detach().cpu().numpy()

print("\n========== TEMPORAL STRUCTURE ==========")
print("Tensor shape:", X.shape)
print("Number of dimensions:", X.ndim)
print("Crop label:", int(label.item()))
print("Field ID:", field_id)

if X.ndim == 2:
    observations, bands = X.shape

    print("Number of observations:", observations)
    print("Number of input features:", bands)

    print("\n========== FEATURE STATISTICS ==========")

    for j in range(bands):
        values = X[:, j]
        valid = values[np.isfinite(values)]

        print(
            f"Feature {j}: "
            f"mean={np.mean(valid) if len(valid) else np.nan:.4f}, "
            f"std={np.std(valid) if len(valid) else np.nan:.4f}, "
            f"min={np.min(valid) if len(valid) else np.nan:.4f}, "
            f"max={np.max(valid) if len(valid) else np.nan:.4f}"
        )

    print("\nMissing values:", np.isnan(X).sum())

    print("\nFirst five observations:")
    print(pd.DataFrame(X[:5]).to_string(index=False))

else:
    print("Unexpected tensor dimensions. Inspect tensor structure manually.")

print("\n========== DATASET ATTRIBUTES ==========")

for attr in dir(dataset):
    if not attr.startswith("_"):
        try:
            value = getattr(dataset, attr)
            if not callable(value):
                print(attr, ":", value)
        except Exception:
            pass

print("\nINSPECTION COMPLETED")
