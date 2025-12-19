import pandas as pd

df = pd.read_csv("data/raw/train.csv")
print(df["diagnosed_diabetes"].value_counts(normalize=True))
