"""Rekayasa fitur P1 (bagian Radit).

Definisi P1 diambil apa adanya dari notebook 02 milik Radit (fungsi ``tambah_fitur_p1``):
selisih dBm pada tiga pasangan sinyal berkorelasi kuat (temuan Bab 2):
``sinyal_1 - sinyal_4``, ``sinyal_6 - sinyal_7``, ``sinyal_3 - sinyal_5``.

Transformasi bersifat row-wise (tidak mempelajari parameter dari data) sehingga tidak
menimbulkan leakage; meski begitu tetap dipasang sebagai langkah Pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from .data import FEATURES

P1_PAIRS = [("sinyal_1", "sinyal_4"), ("sinyal_6", "sinyal_7"), ("sinyal_3", "sinyal_5")]
P1_NAMES = [f"diff_s{a[-1]}_s{b[-1]}" for a, b in P1_PAIRS]


def tambah_fitur_p1(X) -> pd.DataFrame:
    """Tambahkan tiga fitur selisih P1 ke 7 fitur RSSI asli."""
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=FEATURES)
    df = df[FEATURES].copy()
    for (a, b), name in zip(P1_PAIRS, P1_NAMES):
        df[name] = df[a] - df[b]
    return df


def p1_transformer() -> FunctionTransformer:
    return FunctionTransformer(tambah_fitur_p1, validate=False)
