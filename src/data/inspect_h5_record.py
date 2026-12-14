
from pathlib import Path
import h5py

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR / "data" / "raw"
    / "breizhcrops_official" / "2017"
    / "L2A" / "frh01.h5"
)

with h5py.File(H5_PATH, "r") as f:

    print("Searching for first field dataset...\n")

    def find_dataset(name, obj):
        if isinstance(obj, h5py.Dataset):
            print("Dataset path:", name)
            print("Shape:", obj.shape)
            print("Dtype:", obj.dtype)

            data = obj[:]

            print("\nFirst 3 observations:")
            print(data[:3])

            print("\nLast 3 observations:")
            print(data[-3:])

            print("\nColumn minimum:")
            print(data.min(axis=0))

            print("\nColumn maximum:")
            print(data.max(axis=0))

            return True

        return False

    found = False

    def visitor(name, obj):
        global found

        if not found and isinstance(obj, h5py.Dataset):
            found = True
            find_dataset(name, obj)

    f.visititems(visitor)

    if not found:
        print("No datasets found.")
