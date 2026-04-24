import pandas as pd

df = pd.read_csv("summary.csv")

latex = df.pivot_table(
    index=["category"],
    columns=["system"],
    values=["precision", "recall", "f1"]
).to_latex(float_format="%.3f")

print(latex)