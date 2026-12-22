import pandas as pd

kolom = [f"sinyal_{i}" for i in range(1, 8)] + ["ruangan"]

path = r"D:\UAS PEPOL FIKS\wireless+indoor+localization-(Dataset-Utama)\wifi_localization.txt"
df = pd.read_csv(path, sep=r"\s+", header=None, names=kolom)

X, y = df.drop(columns="ruangan"), df["ruangan"]
df.to_csv("wifi_localization_berlabel.csv", index=False)
print(df.shape)                  # harus (2000, 8)
print(y.value_counts().sort_index())   # harus 500 untuk tiap ruangan 1-4
print(df.head())