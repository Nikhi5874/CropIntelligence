
from pathlib import Path
import breizhcrops as bzh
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

sample = dataset[0]

print("\nDATASET ATTRIBUTES")
print([x for x in dir(dataset) if not x.startswith("_")])

print("\nFIRST SAMPLE")
print("Sample type:", type(sample))
print("Sample length:", len(sample))

for i, item in enumerate(sample):
    print(f"\nSample element {i}")
    print("Type:", type(item))

    if isinstance(item, torch.Tensor):
        print("Shape:", item.shape)
        print("Data type:", item.dtype)
        print("First values:")
        print(item[:3] if item.ndim > 0 else item.item())

    elif hasattr(item, "shape"):
        print("Shape:", item.shape)
        print("Data type:", item.dtype)
        print("Value:", item)

    else:
        print("Value:", item)

print("\nINSPECTION COMPLETE")


print("\nFIRST SAMPLE ELEMENT DETAILS")

for i in range(len(sample)):
    item = sample[i]

    print(f"\nElement {i}")
    print("Type:", type(item))
    print("Shape:", getattr(item, "shape", "No shape"))

    if isinstance(item, torch.Tensor):
        if item.ndim == 0:
            print("Value:", item.item())
        else:
            print("First values:", item[:3])

    elif hasattr(item, "shape"):
        print("Value:", item)

    else:
        print("Value:", item)


print("\nSATELLITE OBSERVATION DETAILS")

features = sample[0]

print("Type:", type(features))
print("Shape:", features.shape)
print("Data type:", features.dtype)
print("Number of dimensions:", features.ndim)

print("\nFirst observation:")
print(features[0])

print("\nFirst five observations:")
print(features[:5])


import pandas as pd
import numpy as np

features = sample[0]
label = sample[1]

print("\n===== SATELLITE FEATURE DETAILS =====")
print("Feature shape:", features.shape)
print("Data type:", features.dtype)
print("Dimensions:", features.ndim)
print("Crop label:", label.item())
print("Field ID:", sample[2])

print("\nFirst 5 time steps:")
print(features[:5])

print("\nMissing values:", torch.isnan(features).sum().item())

print("\n===== CROP CLASS MAPPING =====")

mapping_file = (
    PROJECT_DIR / "data" / "raw" / "breizhcrops" / "classmapping.csv"
)

if mapping_file.exists():
    mapping = pd.read_csv(mapping_file)
    print(mapping.to_string(index=False))
else:
    print("Mapping file not found:", mapping_file)

print("Feature shape:", sample[0].shape)
print("Crop label:", sample[1].item())
print("Field ID:", sample[2])

print("\nFULL CROP CLASS MAPPING")
print(mapping.to_string(index=False))

print("\nDATASET ATTRIBUTES")
print([x for x in dir(dataset) if not x.startswith("_")])