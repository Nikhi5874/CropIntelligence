
from pathlib import Path
import h5py
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

H5_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "breizhcrops_official"
    / "2017"
    / "L2A"
    / "frh01.h5"
)

column_min = np.full(3, np.inf)
column_max = np.full(3, -np.inf)
column_nonzero = np.zeros(3, dtype=np.int64)
column_count = np.zeros(3, dtype=np.int64)

fields_inspected = 0
MAX_FIELDS = 100

with h5py.File(H5_PATH, "r") as f:

    def inspect(name, obj):
        global fields_inspected

        if (
            isinstance(obj, h5py.Dataset)
            and obj.ndim == 2
            and obj.shape[1] == 14
        ):
            data = obj[:]

            for i, col in enumerate([11, 12, 13]):
                values = data[:, col]

                column_min[i] = min(
                    column_min[i], np.min(values)
                )
                column_max[i] = max(
                    column_max[i], np.max(values)
                )
                column_nonzero[i] += np.count_nonzero(values)
                column_count[i] += len(values)

            fields_inspected += 1

            if fields_inspected >= MAX_FIELDS:
                return True

    f.visititems(inspect)

print("Fields inspected:", fields_inspected)

for i, name in enumerate(["CLD", "EDG", "SAT"]):
    print(f"\n{name}")
    print("Minimum:", column_min[i])
    print("Maximum:", column_max[i])
    print("Non-zero observations:", column_nonzero[i])
    print("Total observations:", column_count[i])
