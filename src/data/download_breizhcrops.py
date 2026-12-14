
from pathlib import Path
import breizhcrops as bzh

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Keep official dataset separate from our earlier metadata files
DATA_DIR = PROJECT_DIR / "data" / "raw" / "breizhcrops_official"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("CROPINTELLIGENCE - BREIZHCROPS DATA DOWNLOAD")
print("=" * 55)

print("Region: FRH01")
print("Year: 2017")
print("Satellite: Sentinel-2")
print("Processing level: L2A")
print("Storage:", DATA_DIR)

# Automatically downloads the HDF5 database if missing.
# Do not preload the entire dataset into RAM.
dataset = bzh.BreizhCrops(
    region="frh01",
    root=str(DATA_DIR),
    year=2017,
    level="L2A",
    verbose=True,
    preload_ram=False
)

print("\nDATASET READY!")
print("Number of labelled observations:", len(dataset))
print("Maximum sequence length:", dataset.maxseqlength)
print("HDF5 file:", dataset.h5path)
print("Index file:", dataset.indexfile)

print("\nDownload and initialization completed.")
