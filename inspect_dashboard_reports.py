import pandas as pd
from pathlib import Path

files = [
    "reports/rf10/rf10_distribution_shift_summary.csv",
    "reports/rf10/rf10_classwise_distribution_shift.csv",
    "reports/rf11b/rf11b_importance_weighted_shift.csv",
    "reports/rf12/rf12_classwise_weighted_shift.csv",
    "reports/rf13/rf13_correct_vs_incorrect_analysis.csv",
    "reports/rf13/rf13_class_summary.csv",
]

for name in files:
    path = Path(name)
    print("\n" + "=" * 75)
    print(name)

    if path.exists():
        df = pd.read_csv(path)
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))
    else:
        print("FILE NOT FOUND")
