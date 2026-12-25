"""Pemuatan konfigurasi dan dataset (bagian Radit).

Loader menerima dua format yang ada di repositori:
- ``data/wifi_localization.txt``: teks dipisah whitespace, tanpa header (7 RSSI + label);
- ``data/wifi_localization_berlabel.csv``: CSV ber-header ``sinyal_1..sinyal_7,ruangan``.
Format dideteksi dari isi baris pertama, bukan diasumsikan dari ekstensi.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"sinyal_{i}" for i in range(1, 8)]
TARGET = "ruangan"
REQUIRED_KEYS = {"seed", "n_folds", "data_path", "k", "metric", "n_components", "inference_repeats", "figures_dir"}


def resolve(path: str | Path) -> Path:
    """Ubah path relatif (terhadap root repositori) menjadi path absolut saat runtime."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(resolve(path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = REQUIRED_KEYS - set(cfg)
    if missing:
        raise ValueError(f"config.yaml belum memiliki kunci: {sorted(missing)}")
    cfg.setdefault("n_jobs", 1)
    cfg.setdefault("results_dir", "results")
    return cfg


def load_data(path: str | Path | None = None, validate: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Muat dataset dan kembalikan ``(X, y)`` dengan nama kolom baku."""
    path = resolve(path if path is not None else load_config()["data_path"])
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
    if first.strip().lower().startswith("sinyal_") or "," in first:
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        if list(df.columns) != FEATURES + [TARGET]:
            raise ValueError(f"Header CSV tidak sesuai: {list(df.columns)}")
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None, names=FEATURES + [TARGET])
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    if validate:
        if df.shape != (2000, 8):
            raise ValueError(f"Bentuk data seharusnya (2000, 8), ditemukan {df.shape}.")
        if X.isna().any().any():
            raise ValueError("Ditemukan nilai hilang.")
        counts = y.value_counts()
        if sorted(counts.index) != [1, 2, 3, 4] or not (counts == 500).all():
            raise ValueError(f"Harus 4 kelas x 500 sampel, ditemukan {counts.to_dict()}.")
    return X, y
