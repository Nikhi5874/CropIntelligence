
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

print("Total records:", len(dataset))

for i in [0, 1, 2, 10]:
    sample = dataset[i]
    features, label, field_id = sample[:3]

    print(f"\nRecord {i}")
    print("Feature shape:", tuple(features.shape))
    print("Label:", int(label.item()))
    print("Field ID:", field_id)
    print("Data type:", features.dtype)
    print("Missing values:", torch.isnan(features).sum().item())
    print("First observation:", features[0])
