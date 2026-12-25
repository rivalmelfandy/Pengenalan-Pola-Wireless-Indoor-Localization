"""Demo terminal: prediksi ruangan dari 7 nilai RSSI menggunakan results/best_model.joblib.

Contoh:
    python demo_predict.py -64 -56 -61 -66 -71 -82 -81
    python demo_predict.py            (input interaktif)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # agar langkah Pipeline dari src/ dapat di-unpickle

model_path = ROOT / "results" / "best_model.joblib"
if not model_path.exists():
    raise FileNotFoundError("Model belum ada. Jalankan notebook 03 dan 04 terlebih dahulu.")
model = joblib.load(model_path)
features = [f"sinyal_{i}" for i in range(1, 8)]

raw = sys.argv[1:]
if not raw:
    print("Masukkan kekuatan sinyal dari 7 router (dBm). Contoh: -64 -56 -61 -66 -71 -82 -81")
    raw = input("RSSI: ").strip().replace(",", " ").split()
if len(raw) != 7:
    raise ValueError(f"Dibutuhkan tepat 7 nilai, tetapi diterima {len(raw)}.")
X = pd.DataFrame([[float(v) for v in raw]], columns=features)
pred = int(model.predict(X)[0])
proba = model.predict_proba(X)[0]
print(f"\nPrediksi lokasi: Ruangan {pred}")
print("Probabilitas per ruangan:")
for cls, p in zip(model.classes_, proba):
    print(f"  Ruangan {int(cls)}: {p:.4f}")
