# Klasifikasi Lokasi Ruangan Berdasarkan Kekuatan Sinyal WiFi (Wireless Indoor Localization)

UAS Pengenalan Pola — **Kelompok 4**

Judul: _Klasifikasi Lokasi Ruangan Berdasarkan Kekuatan Sinyal Wifi (Wireless Indoor Localization) Menggunakan
k-Nearest Neighbors, Naive Bayes, dan LDA: Analisis Pengaruh Standardisasi Fitur dan Reduksi Dimensi (PCA)
Terhadap Akurasi dan Waktu Inferensi_

| Anggota                 | NIM         | Tanggung jawab                                                                               |
| ----------------------- | ----------- | -------------------------------------------------------------------------------------------- |
| Radit Gilang Ramadhan S | 12450115282 | `src/data.py`, `src/features.py`, EDA, praproses, fitur P1 (notebook 01–02)                  |
| Rifan Sahrul Gunawan    | (12450113215)     | `src/models.py`, `src/evaluate.py`, notebook 03–04, Bab 4 (pemodelan/validasi), Bab 5, Bab 6 |
| Rival Alvian Melfandy   | 12450110941 | `src/plots.py`, `config.yaml`, `requirements.txt`, README, integrasi laporan, slide, demo    |

## Dataset

- Nama: Wireless Indoor Localization — pembuat: Rajen Bhatt (2017), UCI ID 422
- Tautan: https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization (DOI 10.24432/C51880)
- Lisensi: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Isi (diverifikasi otomatis oleh `src/data.py::load_data`): 2.000 sampel, 7 fitur RSSI (dBm), 4 kelas ruangan,
  500 sampel per kelas, tanpa nilai hilang.
- File: `data/wifi_localization.txt` (asli UCI, dipakai `config.yaml`) dan `data/wifi_localization_berlabel.csv`
  (versi ber-header, dibuat `kasih-label.py`). Loader mendeteksi kedua format dari isi file.

## Struktur folder

```
config.yaml                 # konfigurasi bersama (seed, n_folds, grid, path)
requirements.txt            # dependensi terkurasi; requirements-freeze-rival.txt = pip freeze asli
data/                       # dataset
src/data.py                 # load_config, load_data
src/features.py             # fitur P1 (FunctionTransformer)
src/models.py               # build(name, scale, pca), grid(name, pca, cfg)
src/evaluate.py             # nested CV, ringkasan, OOF, error analysis, refit
src/plots.py                # gambar
notebooks/01_telaah_eda.ipynb
notebooks/02_praproses_fitur.ipynb
notebooks/03_pemodelan.ipynb
notebooks/04_evaluasi_tradeoff.ipynb
results/                    # CSV, JSON, best_model.joblib, figures/, tables/
laporan/                    # draf bab laporan
demo_predict.py             # demo prediksi dari 7 nilai RSSI
kasih-label.py              # utilitas pembuat CSV berlabel
tests/                      # unit test loader data dan fitur P1 (unittest bawaan Python)
```

## Instalasi environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Diuji dengan Python 3.14 dan versi paket pada `requirements.txt`.

## Menjalankan notebook

Jalankan berurutan dengan _Restart & Run All_:
`01_telaah_eda` → `02_praproses_fitur` → `03_pemodelan` → `04_evaluasi_tradeoff`.
Notebook 04 membaca `results/summary.csv` hasil notebook 03. Eksekusi otomatis dari root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_telaah_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_praproses_fitur.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_pemodelan.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_evaluasi_tradeoff.ipynb
```

Skema evaluasi: nested CV (outer dan inner `StratifiedKFold(5, shuffle=True, random_state=42)`), tuning
`GridSearchCV(scoring="f1_macro")` hanya pada data latih fold luar, semua transformasi di dalam `Pipeline`.

## Lokasi hasil eksperimen

- `results/metrics_cv.csv` — 13 konfigurasi × 5 fold = 65 baris; `results/summary.csv` — rata-rata ± std.
- `results/metrics_cv_p1.csv`, `summary_p1.csv`, `p1_vs_dasar.csv` — eksperimen fitur P1.
- `results/oof_summary.csv`, `confusion_matrix.csv`, `classification_report.csv`, `error_analysis.csv`,
  `knn_k1_diagnostic.csv`, `tradeoff.csv`, `best_model_selection.json`, `best_model_metadata.json`.
- `results/best_model.joblib` — model terpilih dilatih ulang pada seluruh data.
- `results/figures/` — perbandingan macro-F1, confusion matrix, ROC, PR, trade-off, gap latih-uji
  (bagian Rifan/Rival) serta artefak EDA dan PCA notebook 01–02: `eda_*.png`
  (distribusi kelas, histogram, boxplot per fitur dan per kelas, heatmap korelasi, jarak tetangga
  terdekat) dan `pca_scree.png`, `pca_kumulatif.png`, `pca_proyeksi_pc1_pc2.png` (180 DPI).
- `results/tables/` — tabel pendukung Bab 2 dan prapemrosesan Bab 4 dari notebook 01–02:
  `01_statistik_deskriptif.csv`, `01_distribusi_kelas.csv`, `01_duplikat_per_kelas.csv`,
  `01_outlier_iqr_keseluruhan.csv`, `01_outlier_iqr_per_kelas.csv`, `01_korelasi_fitur.csv`,
  `01_contoh_baris_per_kelas.csv`, `01_urutan_label.csv`, `01_jarak_tetangga.csv`,
  `01_jarak_tetangga_top20.csv`, `01_tabel_temuan.csv`, `02_keputusan_praproses.csv`,
  `02_verifikasi_scaler.csv`, `02_pca_explained_variance.csv`, `02_deskripsi_fitur.csv`,
  `02_statistik_fitur_p1.csv`.
- `laporan/Bab_4_5_6_Rifan.md` — Bab 4 (pemodelan/validasi), Bab 5, Bab 6.

## Unit test

```bash
python -m unittest discover -s tests -v
```

Menguji loader dua format data (txt/CSV), keseimbangan kelas, rancangan P1 (7 fitur asli + 3 fitur
selisih = 10 fitur), nilai selisih yang dihitung ulang, penempatan `FunctionTransformer` P1 di dalam
`Pipeline`, serta grid hyperparameter dari `config.yaml`.

## Demo model

```bash
python demo_predict.py -64 -56 -61 -66 -71 -82 -81
python demo_predict.py        # input interaktif
```
