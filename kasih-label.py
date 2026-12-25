import pandas as pd
from pathlib import Path

# Skrip utilitas (Radit/Rival): membuat versi CSV berlabel dari file asli UCI.
# Path relatif terhadap lokasi skrip ini agar tidak bergantung pada komputer tertentu.
ROOT = Path(__file__).resolve().parent

kolom = [f"sinyal_{i}" for i in range(1, 8)] + ["ruangan"]

path = ROOT / "data" / "wifi_localization.txt"
df = pd.read_csv(path, sep=r"\s+", header=None, names=kolom)

X, y = df.drop(columns="ruangan"), df["ruangan"]
df.to_csv(ROOT / "data" / "wifi_localization_berlabel.csv", index=False)
print(df.shape)                  # harus (2000, 8)
print(y.value_counts().sort_index())   # harus 500 untuk tiap ruangan 1-4
print(df.head())
