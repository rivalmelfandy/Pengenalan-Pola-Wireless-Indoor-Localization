# Bagian Rifan — Bab 4 (Pemodelan & Validasi), Bab 5 (Hasil), Bab 6 (Pembahasan)

> Semua angka berasal dari eksekusi `notebooks/03_pemodelan.ipynb` dan `notebooks/04_evaluasi_tradeoff.ipynb`
> (Restart & Run All, 25-12-2026, Python 3.14, scikit-learn 1.9.1) dan dapat dicek pada `results/*.csv`.
> Penulisan desimal memakai koma dan tiga angka di belakang koma. Waktu komputasi bergantung pada perangkat.
> Penanda **[Fakta]** = keluaran kode; **[Hipotesis]** = interpretasi yang belum dibuktikan.

## Bab 4 — Pemodelan dan Validasi

### 4.x Algoritma dan konfigurasi

Dibandingkan empat estimator: `DummyClassifier(strategy="most_frequent")` sebagai baseline, k-Nearest Neighbors
(k-NN), Gaussian Naive Bayes (GNB), dan Linear Discriminant Analysis (LDA). Tiga algoritma utama dikombinasikan
dengan StandardScaler (ON/OFF) dan PCA (ON/OFF) sehingga terdapat 12 konfigurasi + 1 baseline = **13 konfigurasi**.

**Tabel 4.1** Ruang pencarian hyperparameter

| Komponen | Parameter | Nilai |
|---|---|---|
| k-NN | `n_neighbors` | 1, 3, 5, 7, 9, 11, 15, 21 |
| k-NN | `metric` | euclidean, manhattan |
| k-NN | `weights` | uniform (tetap) |
| GNB, LDA | — | parameter bawaan scikit-learn |
| PCA (bila aktif) | `n_components` | 2, 3, 4, 5, 6 |

### 4.y Pipeline dan nested cross-validation

Seluruh transformasi (StandardScaler, PCA, dan fitur P1 pada eksperimen tambahan) ditempatkan di dalam
`sklearn.Pipeline` (`src/models.py::build`) sehingga parameter transformasi hanya dipelajari dari data latih fold.
Evaluasi memakai nested CV (`src/evaluate.py`):

- Outer: `StratifiedKFold(5, shuffle=True, random_state=42)` untuk estimasi performa.
- Inner: `StratifiedKFold(5, shuffle=True, random_state=42)` di dalam `GridSearchCV(scoring="f1_macro")`,
  dijalankan hanya pada data latih fold luar.

Metrik per fold luar: accuracy, precision macro, recall macro, F1 macro (data uji), metrik yang sama pada data latih
(analisis overfitting), `fit_time` (termasuk tuning inner), waktu inferensi per sampel (`time.perf_counter()`,
10 pengulangan, dilaporkan rata-rata dan standar deviasi), serta parameter terbaik tiap fold. Hasil:
`results/metrics_cv.csv` (65 baris = 13 × 5) dan `results/summary.csv`.

Pemilihan model: macro-F1 rata-rata outer CV. Bila selisih terhadap model teratas tidak melebihi standar deviasi
terbesar pasangan, keunggulan dianggap tidak didukung data dan dipilih konfigurasi yang lebih sederhana/cepat.
Model terpilih dievaluasi ulang dengan `cross_val_predict` terhadap estimator `GridSearchCV` (prediksi out-of-fold,
OOF), lalu dilatih ulang pada seluruh data dan disimpan ke `results/best_model.joblib`.

## Bab 5 — Hasil Eksperimen

**Tabel 5.1** Performa 13 konfigurasi (nested 5-fold CV, rata-rata ± std antar-fold luar) — sumber `results/summary.csv`

| Peringkat | Konfigurasi | Akurasi | Precision macro | Recall macro | Macro-F1 | Waktu fit+tuning (s/fold) | Inferensi (ms/sampel) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | knn, tanpa scaler, tanpa PCA | 0,987 ± 0,004 | 0,987 | 0,987 | 0,987 ± 0,004 | 0,781 | 0,009 ± 0,001 |
| 2 | knn, scaler, tanpa PCA | 0,985 ± 0,004 | 0,985 | 0,985 | 0,985 ± 0,004 | 0,933 | 0,013 ± 0,002 |
| 3 | knn, scaler, PCA | 0,985 ± 0,007 | 0,985 | 0,985 | 0,985 ± 0,007 | 4,331 | 0,010 ± 0,002 |
| 4 | knn, tanpa scaler, PCA | 0,984 ± 0,007 | 0,984 | 0,984 | 0,984 ± 0,007 | 3,650 | 0,008 ± 0,001 |
| 5 | gnb, tanpa scaler, tanpa PCA | 0,983 ± 0,006 | 0,983 | 0,983 | 0,983 ± 0,006 | 0,038 | 0,002 ± 0,000 |
| 6 | gnb, scaler, tanpa PCA | 0,983 ± 0,006 | 0,983 | 0,983 | 0,983 ± 0,006 | 0,042 | 0,002 ± 0,000 |
| 7 | gnb, tanpa scaler, PCA | 0,983 ± 0,008 | 0,983 | 0,983 | 0,983 ± 0,008 | 0,186 | 0,002 ± 0,000 |
| 8 | lda, tanpa scaler, PCA | 0,973 ± 0,009 | 0,975 | 0,973 | 0,973 ± 0,009 | 0,184 | 0,002 ± 0,000 |
| 9 | lda, scaler, PCA | 0,972 ± 0,009 | 0,975 | 0,972 | 0,972 ± 0,009 | 0,220 | 0,003 ± 0,000 |
| 10 | lda, tanpa scaler, tanpa PCA | 0,972 ± 0,010 | 0,974 | 0,972 | 0,972 ± 0,009 | 0,038 | 0,002 ± 0,000 |
| 11 | lda, scaler, tanpa PCA | 0,972 ± 0,010 | 0,974 | 0,972 | 0,972 ± 0,009 | 0,044 | 0,003 ± 0,000 |
| 12 | gnb, scaler, PCA | 0,954 ± 0,015 | 0,956 | 0,954 | 0,954 ± 0,015 | 0,212 | 0,003 ± 0,000 |
| 13 | Dummy (most_frequent) | 0,250 ± 0,000 | 0,063 | 0,250 | 0,100 ± 0,000 | 0,023 | 0,000 ± 0,000 |

Catatan: std inferensi pada tabel adalah std antar-fold dari rata-rata 10 pengulangan; std antar-pengulangan per fold
tersedia di kolom `inference_ms_per_sample_std_repeats` pada `metrics_cv.csv`.

**Tabel 5.2** Parameter terpilih inner CV (ringkas, sumber `results/metrics_cv.csv`)

| Konfigurasi | Parameter terpilih pada fold 1–5 |
|---|---|
| knn, tanpa scaler, tanpa PCA | k=3 euclidean (fold 1–4); k=1 manhattan (fold 5) |
| knn, scaler, tanpa PCA | k=3/5, mayoritas manhattan |
| knn, scaler, PCA | k=3 euclidean, 6 komponen (fold 1–4); k=7 manhattan, 6 komponen (fold 5) |
| knn, tanpa scaler, PCA | k ∈ {1, 3, 7}; 6 komponen (4 fold), 5 komponen (1 fold) |
| gnb, tanpa scaler, PCA | 3 komponen pada semua fold |
| gnb, scaler, PCA | 4–6 komponen |
| lda, tanpa scaler, PCA | 5 komponen (4 fold), 4 komponen (1 fold) |
| lda, scaler, PCA | 6 komponen pada semua fold |

**[Fakta] Model terpilih:** `gnb__no-scale__no-pca` (GNB tanpa scaler/PCA). Macro-F1 tertinggi dimiliki
`knn__no-scale__no-pca` (0,987 ± 0,004); selisihnya terhadap GNB 0,004, lebih kecil daripada std GNB (0,006).
Tujuh konfigurasi (empat k-NN dan tiga GNB) berada dalam rentang satu std dari model teratas
(`results/best_model_selection.json`).

**Tabel 5.3** Metrik out-of-fold model terpilih (`results/oof_summary.csv`)

| Akurasi | Precision macro | Recall macro | Macro-F1 | Macro ROC-AUC (OvR) | Macro AP | Jumlah salah |
|---:|---:|---:|---:|---:|---:|---:|
| 0,983 | 0,983 | 0,983 | 0,983 | 0,999 | 0,997 | 34 dari 2.000 |

**Tabel 5.4** Confusion matrix OOF (baris = aktual, kolom = prediksi; `results/confusion_matrix.csv`)

| | Pred. 1 | Pred. 2 | Pred. 3 | Pred. 4 |
|---|---:|---:|---:|---:|
| Aktual 1 | 498 | 0 | 2 | 0 |
| Aktual 2 | 0 | 478 | 22 | 0 |
| Aktual 3 | 3 | 2 | 493 | 2 |
| Aktual 4 | 2 | 0 | 1 | 497 |

**Tabel 5.5** Classification report per kelas (`results/classification_report.csv`)

| Ruangan | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 1 | 0,990 | 0,996 | 0,993 | 500 |
| 2 | 0,996 | 0,956 | 0,976 | 500 |
| 3 | 0,952 | 0,986 | 0,969 | 500 |
| 4 | 0,996 | 0,994 | 0,995 | 500 |
| Macro avg | 0,983 | 0,983 | 0,983 | 2.000 |

**Tabel 5.6** Eksperimen tambahan fitur P1 Radit (skema CV identik; `results/p1_vs_dasar.csv`)

| Konfigurasi | Macro-F1 dasar | Macro-F1 + P1 | Δ (P1 − dasar) | |Δ| > std maks? |
|---|---:|---:|---:|---|
| knn, tanpa scaler, tanpa PCA | 0,987 ± 0,004 | 0,983 ± 0,007 | −0,004 | tidak |
| knn, scaler, tanpa PCA | 0,985 ± 0,004 | 0,979 ± 0,007 | −0,006 | tidak |
| knn, scaler, PCA | 0,985 ± 0,007 | 0,965 ± 0,011 | −0,019 | ya |
| knn, tanpa scaler, PCA | 0,984 ± 0,007 | 0,980 ± 0,005 | −0,005 | tidak |
| gnb, tanpa scaler, tanpa PCA | 0,983 ± 0,006 | 0,979 ± 0,004 | −0,004 | tidak |
| gnb, scaler, tanpa PCA | 0,983 ± 0,006 | 0,979 ± 0,004 | −0,004 | tidak |
| gnb, tanpa scaler, PCA | 0,983 ± 0,008 | 0,973 ± 0,009 | −0,010 | ya |
| lda, tanpa scaler, PCA | 0,973 ± 0,009 | 0,972 ± 0,008 | −0,001 | tidak |
| lda, scaler, PCA | 0,972 ± 0,009 | 0,962 ± 0,007 | −0,010 | ya |
| lda, tanpa scaler, tanpa PCA | 0,972 ± 0,009 | 0,972 ± 0,009 | 0,000 | tidak |
| lda, scaler, tanpa PCA | 0,972 ± 0,009 | 0,972 ± 0,009 | 0,000 | tidak |
| gnb, scaler, PCA | 0,954 ± 0,015 | 0,946 ± 0,016 | −0,008 | tidak |

**Gambar 5.1** Perbandingan macro-F1 13 konfigurasi — `results/figures/perbandingan_macro_f1.png`
**Gambar 5.2** Confusion matrix OOF model terpilih — `results/figures/confusion_matrix_best.png`
**Gambar 5.3** Kurva ROC one-vs-rest — `results/figures/roc_ovr_best.png`
**Gambar 5.4** Kurva Precision-Recall one-vs-rest — `results/figures/precision_recall_ovr_best.png`
**Gambar 5.5** Trade-off macro-F1 vs waktu inferensi — `results/figures/tradeoff_f1_inferensi.png`
**Gambar 5.6** Selisih macro-F1 latih − uji — `results/figures/gap_train_test.png`

## Bab 6 — Pembahasan

### 6.1 Pemilihan model dan trade-off

**[Fakta]** k-NN tanpa scaler/PCA memiliki macro-F1 rata-rata tertinggi (0,987 ± 0,004), tetapi selisihnya terhadap
GNB tanpa scaler/PCA (0,983 ± 0,006) hanya 0,004 dan lebih kecil daripada variasi antar-fold. Karena itu **tidak
dapat diklaim bahwa k-NN lebih unggul secara meyakinkan**. GNB membutuhkan waktu fit+tuning 0,038 s/fold
(k-NN: 0,781 s/fold, karena grid 16 kandidat) dan inferensi 0,002 ms/sampel (k-NN: 0,009 ms/sampel, sekitar
empat kali lebih lambat), serta tidak perlu menyimpan seluruh data latih. Atas dasar kesederhanaan dan biaya,
GNB tanpa scaler/PCA dipilih sebagai model akhir (Tabel 6.1 lengkap: `results/tradeoff.csv`). Jika prioritas
mutlak adalah macro-F1 rata-rata, k-NN k=3 euclidean tetap merupakan alternatif yang sah.

### 6.2 Pengaruh standardisasi dan PCA

**[Fakta]** Standardisasi tidak mengubah macro-F1 GNB dan LDA tanpa PCA (identik hingga tiga desimal); pada k-NN,
scaler menurunkan rata-rata sedikit (0,987 → 0,985) namun masih di dalam std. PCA tidak meningkatkan performa
satu pun algoritma secara bermakna. Penurunan terbesar terjadi pada GNB + scaler + PCA (0,954 ± 0,015).
**[Hipotesis]** Ketujuh fitur RSSI sudah berskala dBm yang sebanding, sehingga scaling tidak memberi informasi baru;
PCA setelah standardisasi memutar ruang fitur menjadi komponen yang distribusi per-kelasnya kurang sesuai dengan
asumsi independensi GNB, sementara PCA tanpa scaling (3 komponen) masih mempertahankan arah variansi utama.

### 6.3 Analisis kesalahan

**[Fakta]** Dari 2.000 prediksi OOF terdapat 34 kesalahan; pola dominan adalah Ruangan 2 → Ruangan 3 (22 sampel),
sehingga recall Ruangan 2 (0,956) dan precision Ruangan 3 (0,952) paling rendah.

**Tabel 6.2** Delapan kesalahan OOF dengan probabilitas prediksi tertinggi (`results/error_analysis.csv`)

| Indeks | s1 | s2 | s3 | s4 | s5 | s6 | s7 | Benar | Prediksi | Prob. | d(centroid benar) | d(centroid prediksi) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1209 | −50 | −60 | −73 | −58 | −68 | −88 | −92 | 3 | 1 | 1,000 | 25,526 | 21,381 |
| 566 | −48 | −58 | −57 | −45 | −73 | −86 | −92 | 2 | 3 | 0,999 | 27,108 | 16,621 |
| 794 | −48 | −56 | −55 | −46 | −65 | −86 | −79 | 2 | 3 | 0,999 | 20,288 | 8,072 |
| 996 | −50 | −56 | −55 | −47 | −63 | −86 | −77 | 2 | 3 | 0,999 | 21,221 | 8,500 |
| 997 | −48 | −57 | −56 | −49 | −64 | −87 | −76 | 2 | 3 | 0,998 | 21,484 | 9,695 |
| 807 | −47 | −58 | −55 | −45 | −62 | −79 | −85 | 2 | 3 | 0,997 | 19,298 | 8,309 |
| 1243 | −63 | −52 | −51 | −56 | −59 | −89 | −84 | 3 | 4 | 0,995 | 17,090 | 12,276 |
| 810 | −46 | −59 | −54 | −52 | −67 | −77 | −83 | 2 | 3 | 0,994 | 20,160 | 8,189 |

**[Fakta]** Pada kedelapan sampel, jarak Euclidean ke centroid kelas prediksi (dihitung dari data latih fold yang
bersangkutan) lebih kecil daripada ke centroid kelas benar. **[Hipotesis]** Sampel-sampel tersebut kemungkinan
diambil di lokasi yang secara fisik dekat batas Ruangan 2–3 atau mengalami fluktuasi RSSI (multipath, halangan
tubuh/perabot) sehingga polanya tumpang tindih dengan kelas lain; dataset tidak memuat koordinat sehingga
dugaan ini tidak dapat diverifikasi.

### 6.4 Overfitting

**[Fakta]** Gap macro-F1 latih − uji GNB dan LDA ≤ 0,003, sedangkan k-NN 0,006–0,012. Diagnostik k-NN k=1
(`results/knn_k1_diagnostic.csv`) menghasilkan macro-F1 latih 1,000 pada semua fold untuk kedua metrik dengan/
tanpa scaler, sementara macro-F1 uji 0,983–0,986 (euclidean tanpa scaler: 0,986 ± 0,006). Skor latih sempurna
menunjukkan k=1 menghafal data latih; inner CV umumnya memilih k=3 (dan k=1 hanya pada sebagian fold), yaitu
kompromi variansi–bias. Meskipun demikian, skor uji k=1 tetap tinggi, sehingga overfitting di sini tidak
menyebabkan penurunan generalisasi yang besar pada dataset ini.

### 6.5 Fitur P1

**[Fakta]** Penambahan tiga fitur selisih P1 tidak meningkatkan macro-F1 pada konfigurasi mana pun (Tabel 5.6);
penurunan melampaui std pada tiga konfigurasi ber-PCA. **[Hipotesis]** Fitur selisih merupakan kombinasi linear
fitur asli sehingga tidak menambah informasi bagi LDA (Δ ≈ 0) dan menambah redundansi bagi GNB/k-NN.
Keputusan mempertahankan atau tidak P1 diserahkan kepada Radit.

### 6.6 Pembandingan dengan studi terdahulu

More Sánchez (2022) melaporkan akurasi Naive Bayes 99,00% dan k-NN 98,833% pada dataset ini dengan normalisasi
0–100 dan pembagian 70:30. Angka tersebut tidak dapat dibandingkan langsung karena skema validasi berbeda; hasil
ini (0,983–0,987) berasal dari nested 5-fold CV dengan tuning di dalam fold latih.

### 6.7 Keterbatasan

1. Hanya satu dataset, satu gedung, empat kelas; generalisasi ke gedung/perangkat lain tidak diukur.
2. Tidak ada informasi waktu/lokasi pengambilan sehingga kemungkinan korelasi antar-sampel tidak dapat dikontrol.
3. Waktu komputasi diukur pada satu mesin dengan pembatasan thread BLAS = 1; nilainya relatif, bukan absolut.
4. Nested CV dengan satu seed; variasi akibat pembagian fold lain belum dieksplorasi (repeated CV).

## Referensi bagian ini

1. R. Bhatt, "Wireless Indoor Localization," UCI Machine Learning Repository, 2017. DOI: 10.24432/C51880.
2. J. More Sánchez, "Algoritmos supervisados de machine learning para determinar la ubicación de dispositivos wifi," Actas del CIIS, 111–122, 2022. DOI: 10.26439/ciis2022.6074.
3. T. Cover dan P. Hart, "Nearest neighbor pattern classification," IEEE Trans. Inf. Theory, 13(1), 21–27, 1967.
4. C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.
5. F. Pedregosa dkk., "Scikit-learn: Machine Learning in Python," JMLR, 12, 2825–2830, 2011.
