import pandas as pd

path = "reports/rf13/rf13_correct_vs_incorrect_analysis.csv"
df = pd.read_csv(path)

for cls in ["permanent meadows", "temporary meadows"]:
    result = (
        df[df["actual_class"] == cls]
        .sort_values("absolute_smd", ascending=False)
        .head(15)
    )

    print("\n" + cls.upper())
    print(result[
        ["feature", "standardized_mean_difference",
         "ks_statistic", "correct_mean", "incorrect_mean"]
    ].to_string(index=False))
