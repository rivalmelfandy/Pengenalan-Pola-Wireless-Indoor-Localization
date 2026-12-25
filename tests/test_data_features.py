"""Unit test ringan untuk loader data dan fitur P1 (bagian Radit).

Jalankan dari root repositori:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import FEATURES, TARGET, load_config, load_data  # noqa: E402
from src.features import P1_NAMES, P1_PAIRS, p1_transformer, tambah_fitur_p1  # noqa: E402
from src.models import build, grid  # noqa: E402


class TestLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "config.yaml")
        cls.X, cls.y = load_data(cls.cfg["data_path"])

    def test_bentuk_dan_kolom(self):
        self.assertEqual(self.X.shape, (2000, 7))
        self.assertEqual(self.y.shape, (2000,))
        self.assertEqual(list(self.X.columns), FEATURES)
        self.assertEqual(TARGET, "ruangan")

    def test_kelas_seimbang(self):
        counts = self.y.value_counts().sort_index()
        self.assertEqual(sorted(counts.index), [1, 2, 3, 4])
        self.assertTrue((counts == 500).all())

    def test_format_csv_dan_txt_identik(self):
        X_csv, y_csv = load_data(ROOT / "data" / "wifi_localization_berlabel.csv")
        self.assertTrue(self.X.reset_index(drop=True).equals(X_csv.reset_index(drop=True)))
        self.assertTrue(self.y.reset_index(drop=True).equals(y_csv.reset_index(drop=True)))

    def test_tanpa_missing(self):
        self.assertFalse(self.X.isna().any().any())


class TestFiturP1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "config.yaml")
        cls.X, cls.y = load_data(cls.cfg["data_path"])
        cls.X_p1 = tambah_fitur_p1(cls.X)

    def test_rancangan_p1_tiga_selisih(self):
        self.assertEqual(P1_PAIRS, [("sinyal_1", "sinyal_4"), ("sinyal_6", "sinyal_7"), ("sinyal_3", "sinyal_5")])
        self.assertEqual(P1_NAMES, ["diff_s1_s4", "diff_s6_s7", "diff_s3_s5"])

    def test_total_fitur_sepuluh(self):
        self.assertEqual(self.X_p1.shape, (2000, 10))
        self.assertEqual(list(self.X_p1.columns), FEATURES + P1_NAMES)

    def test_nilai_selisih_benar(self):
        head = self.X.head()
        out = tambah_fitur_p1(head)
        self.assertEqual(len(out), len(head))
        for (a, b), name in zip(P1_PAIRS, P1_NAMES):
            self.assertTrue((out[name] == head[a] - head[b]).all())

    def test_transformer_dalam_pipeline(self):
        pipe = build("knn", scale=True, pca=False, seed=self.cfg["seed"], p1=True)
        self.assertEqual([s for s, _ in pipe.steps], ["p1", "scaler", "clf"])
        transformed = p1_transformer().transform(self.X.head())
        self.assertEqual(transformed.shape, (5, 10))

    def test_grid_hyperparameter(self):
        self.assertEqual(grid("knn", False, self.cfg)["clf__n_neighbors"], list(self.cfg["k"]))
        self.assertEqual(grid("knn", True, self.cfg)["pca__n_components"], list(self.cfg["n_components"]))
        self.assertEqual(grid("gnb", False, self.cfg), {})


if __name__ == "__main__":
    unittest.main()
