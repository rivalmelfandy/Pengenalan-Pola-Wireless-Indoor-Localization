# Log Revisi Laporan Akhir UAS Pengenalan Pola — Kelompok 4

Tanggal audit dan penyempurnaan: 26 Desember 2026
Dokumen sumber (backup tetap utuh): `laporan/LAPORAN_UAS_KELOMPOK04_DAFTAR_ISI.docx`
Dokumen final: `laporan/LAPORAN_UAS_KELOMPOK04_FINAL.docx` dan `laporan/LAPORAN_UAS_KELOMPOK04_FINAL.pdf`

## 1. Commit Awal dan Commit Akhir
- Commit awal lokal pada `integrasi-rifan`: `7261e8f` (*Final validation of integrated project*).
- Commit setelah sinkronisasi dari `origin/main` (fast-forward): `9e74e38` (*Update project*, setelah merge PR #1 `df98521`).
- Commit final setelah penyimpanan laporan dan log ini: tercatat pada `integrasi-rifan` dengan pesan `"Refine final UAS report and academic formatting"`.

## 2. Status Pull / Sinkronisasi GitHub
- `git fetch --all --prune` menunjukkan `origin/integrasi-rifan` berada pada `7261e8f` (sama dengan `HEAD` lokal), sedangkan `origin/main` telah maju ke `9e74e38` (memuat merge PR #1 `df98521` dan commit Radit `9e74e38` berisi 16 grafik EDA/PCA di `results/figures/`, 16 tabel CSV di `results/tables/`, `tests/test_data_features.py`, serta pembaruan `README.md` dan Notebook 01–02).
- **Tindakan:** Dilakukan `git merge --ff-only origin/main` ke branch `integrasi-rifan` (fast-forward bersih tanpa konflik) agar seluruh artefak terbaru Radit tersedia untuk verifikasi laporan. Tidak dilakukan reset, force pull, ataupun perubahan pada branch `main`.

## 3. Daftar File Sumber yang Dibaca dan Diverifikasi
- Dokumen sumber: `laporan/LAPORAN_UAS_KELOMPOK04_DAFTAR_ISI.docx` (316 paragraf, 25 tabel, 13 gambar).
- Konfigurasi & dokumentasi: `README.md`, `config.yaml`, `requirements.txt`, `laporan/Bab_4_5_6_Rifan.md`.
- Kode & pengujian: `src/data.py`, `src/features.py`, `src/models.py`, `src/evaluate.py`, `src/plots.py`, `tests/test_data_features.py` (9/9 unit test lulus).
- Notebook: `notebooks/01_telaah_eda.ipynb`, `02_praproses_fitur.ipynb`, `03_pemodelan.ipynb`, `04_evaluasi_tradeoff.ipynb`.
- Artefak hasil: `results/metrics_cv.csv` (65 baris), `results/summary.csv` (13 baris), `results/oof_summary.csv`, `results/confusion_matrix.csv`, `results/classification_report.csv`, `results/p1_vs_dasar.csv`, `results/error_analysis.csv`, `results/knn_k1_diagnostic.csv`, `results/best_model.joblib`, `results/figures/*.png`, serta `results/tables/01_*.csv` dan `02_*.csv`.

## 4. Daftar Isi yang Diringkas atau Direvisi
- **Bab 1 (Pendahuluan):** Latar belakang dipadatkan dari 10 paragraf panjang menjadi 3 paragraf padat tanpa menghilangkan konteks Wi-Fi fingerprinting, dataset UCI 422, tiga algoritma utama, standardisasi, PCA, fitur P1, dan pencegahan data leakage.
- **Bab 2 (Telaah Dataset):** Subbab 2.1–2.7 digabung secara logis menjadi 2.1–2.3. Tabel statistik deskriptif (Tabel 2.1), heatmap korelasi (Gambar 2.1), dan boxplot per kelas (Gambar 2.2) dipertahankan di isi utama; tabel outlier per kelas dan tiga grafik deskriptif tambahan (distribusi kelas, histogram, varians kumulatif PCA) dipindahkan ke **Lampiran E**.
- **Bab 3 (Dasar Teori):** 8 subbab dan 9 tabel persamaan berbaris banyak diringkas menjadi 5 subbab (3.1–3.5) dengan notasi matematis ringkas (Unicode superskrip/subskrip) yang langsung relevan dengan eksperimen.
- **Bab 4 (Metodologi):** 6 subbab dipadatkan menjadi 4 subbab (4.1–4.4). **Gambar 4.1 (Diagram Alir Pipeline Eksperimen) dibuat ulang** karena gambar lama masih mencantumkan *Inner Stratified 3-Fold CV* dan *k: 3, 5, 7, 9, 11; p: 1, 2*, sedangkan kode aktual menggunakan *Inner Stratified 5-Fold CV* dan *k: [1, 3, 5, 7, 9, 11, 15, 21]; metric: [euclidean, manhattan]; weights: uniform*.
- **Bab 5 (Hasil):** Seluruh 13 konfigurasi (Tabel 5.1), evaluasi OOF (Tabel 5.2), confusion matrix (Tabel 5.3 & Gambar 5.2), classification report (Tabel 5.4), ROC & PR (Gambar 5.3–5.4), trade-off & gap (Gambar 5.5–5.6), serta perbandingan P1 (Tabel 5.5) dipertahankan penuh di isi utama.
- **Bab 6 (Pembahasan):** Dipadatkan menjadi 4 subbab (6.1–6.4) dengan penanda tegas `[Fakta]` dan `[Hipotesis]`, mempertahankan Tabel 6.1 (8 sampel salah prediksi), diagnostik k-NN `k=1`, dan empat keterbatasan.
- **Bab 7 (Kesimpulan dan Saran):** Empat poin kesimpulan menjawab langsung empat rumusan masalah, diikuti empat poin saran.

## 5. Daftar Koreksi Bahasa dan Ejaan
- Bab 4.1: `"standardisasi, dari reduksi dimensi"` → `"standardisasi, dan reduksi dimensi"`; `"pembagian sebuah data"` → `"pembagian data"`; `"sklearn,pipeline,Pipeline"` → `"sklearn.pipeline.Pipeline"`; `"ekperimen"` → `"eksperimen"`; penghapusan spasi ganda.
- Bab 4.2 & 4.3: `"sinyal _4"` → `"sinyal_4"`; perbaikan tanda kurung `(sinyal_1 − sinyal_4)`, `(sinyal_6 − sinyal_7)`, `(sinyal_3 − sinyal_5)`; konsistensi nama `diff_s1_s4`, `diff_s6_s7`, `diff_s3_s5`.
- Bab 4.4: `"ekseprimen"` → `"eksperimen"`; penambahan spasi pada `"data latih (400 sampel per kelas)"`; konsistensi `Outer CV` dan `Inner CV`.
- Bab 4.5: `"trnasformasi"` → `"transformasi"`; `"Hyperparamter"` → `"Hyperparameter"`; `"sebuah kebocoran informasi"` → `"kebocoran informasi"`.
- Konsistensi istilah di seluruh laporan: `Wi-Fi`, `k-NN`, `Gaussian Naive Bayes (GNB)`, `LDA`, `PCA`, `RSSI`, `macro-F1`, `prapemrosesan`, `validasi silang`, `inferensi`, serta format tiga angka di belakang koma dengan pemisah desimal koma (mis. `0,987 ± 0,004`, `0,983 ± 0,006`).

## 6. Perbaikan Penomoran dan Spasi
- Hierarki judul distandarkan: `BAB 1 PENDAHULUAN` (Heading 1, kapital, tebal, tengah), `1.1`, `1.2`, dst. (Heading 2, tebal, rata kiri, hanging indent 0,85 cm).
- Daftar bernomor di Bab 1 (1.2, 1.3, 1.4) dan Bab 7 (7.1, 7.2) memakai definisi numbering XML Word terpisah dengan `startOverride=1` dan hanging indent seragam (kiri 0,75 cm, gantung 0,50 cm) sehingga setiap daftar dimulai dari `1.` dan baris lanjutan sejajar teks.
- Format utama dipertahankan ketat: kertas A4, margin T=3 cm, B=3 cm, L=4 cm, R=3 cm, Times New Roman 12 pt, spasi 1,15, rata kiri-kanan untuk paragraf narasi (dan rata kiri untuk baris URL panjang pada Lampiran agar tidak meregang).

## 7. Perubahan Daftar Isi, Daftar Gambar, Daftar Tabel, dan Nomor Halaman
- Daftar Isi (`TOC \o "1-2"`), Daftar Gambar (`TOC \c "Gambar"`), dan Daftar Tabel (`TOC \c "Tabel"`) dibangun dengan field Word asli (`SEQ Gambar` dan `SEQ Tabel`), lalu diperbarui dua tahap lewat Microsoft Word COM.
- Seluruh nomor halaman pada Daftar Isi, Daftar Gambar, dan Daftar Tabel memakai font normal (**tidak bold**), rata kanan dengan dot leader seragam pada tab stop 14,0 cm.
- Bagian Sampul tanpa nomor halaman; Bagian Awal (Abstrak, Daftar Isi, Daftar Gambar, Daftar Tabel) memakai angka Romawi kecil (`i`–`v`); Bagian Isi hingga Lampiran memakai angka Arab (`1`–`19`).

## 8. Perbaikan Tabel dan Gambar
- Seluruh judul tabel diletakkan **di atas tabel** (memperbaiki Tabel 2.5, 5.1, 5.2, 5.3, 5.4, 5.5, dan 6.1 yang sebelumnya di bawah tabel) dengan `keep_with_next=True`.
- Judul kolom Tabel 5.1 yang terpotong (`"Ran"/"k"`) diganti `"No."` dengan lebar kolom eksplisit.
- Tabel 4.1: `"LinearDiscriminantAnalysis"` yang terpotong diganti `"LDA (Linear Discriminant Analysis)"`.
- Tabel 5.5 dan Tabel 6.1 ditempatkan utuh pada satu halaman tanpa memisahkan baris akhir maupun meninggalkan header yatim (`w:tblHeader`, `w:cantSplit`, dan `keep_with_next` pada baris header).
- Seluruh keterangan gambar diletakkan **di bawah gambar**; pasangan grafik (Gambar 2.1–2.2, 5.3–5.4, 5.5–5.6) disejajarkan pada baseline bawah yang sama.

## 9. Koreksi Referensi (Daftar Pustaka)
- Referensi `[3]` diperbaiki dari `IEEE. Inf. Theory ... Trans` menjadi format IEEE yang benar: `T. M. Cover and P. E. Hart, “Nearest neighbor pattern classification,” IEEE Trans. Inf. Theory, vol. 13, no. 1, pp. 21–27, 1967, doi: 10.1109/TIT.1967.1053964.`
- Seluruh 6 referensi `[1]`–`[6]` memakai format IEEE konsisten (hanging indent 0,85 cm, judul jurnal/buku miring) dan seluruhnya dirujuk dalam teks isi. Tidak ada referensi fiktif.

## 10. Jumlah Halaman Awal dan Akhir
- **Dokumen awal (`LAPORAN_UAS_KELOMPOK04_DAFTAR_ISI.docx`):** 40 halaman total, dengan isi Bab 1–7 sebanyak **31 halaman** (halaman Arab 1–31).
- **Dokumen final (`LAPORAN_UAS_KELOMPOK04_FINAL.docx` / `.pdf`):** **25 halaman total**:
  - Sampul: 1 halaman (tanpa nomor).
  - Bagian Awal (Abstrak, Daftar Isi, Daftar Gambar, Daftar Tabel): 5 halaman (`i`–`v`).
  - **Isi Utama (Bab 1–7): tepat 15 halaman (`1`–`15`)** — memenuhi batas maksimal 15 halaman isi sesuai panduan UAS.
  - Daftar Pustaka: 1 halaman (`16`).
  - Lampiran (A–E): 3 halaman (`17`–`19`).

## 11. Hasil Verifikasi Metrik dengan CSV Terbaru
Seluruh angka pada laporan dibaca langsung secara programatis dari CSV terbaru:
- Dataset: 2.000 sampel, 7 fitur RSSI, 4 kelas × 500 sampel, 0 missing, 0 duplikat.
- Nested 5-fold CV (seed 42, 13 konfigurasi, 65 baris): k-NN tanpa scaler/PCA tertinggi (`0,987 ± 0,004`, fit `1,011 s/fold`, inferensi `0,011 ± 0,001 ms/sampel`); GNB tanpa scaler/PCA terpilih (`0,983 ± 0,006`, fit `0,042 s/fold`, inferensi `0,002 ± 0,000 ms/sampel`); LDA tanpa scaler/PCA (`0,972 ± 0,009`); Dummy (`0,100 ± 0,000`, akurasi `0,250`).
- OOF GNB: akurasi `0,983`, precision macro `0,983`, recall macro `0,983`, macro-F1 `0,983`, macro ROC-AUC `0,999`, macro AP `0,997`, 34 kesalahan (22 sampel Ruangan 2 → Ruangan 3).
- Diagnostik k-NN `k=1`: macro-F1 latih `1,000`, uji `0,983–0,986`.
- Fitur P1 (`diff_s1_s4`, `diff_s6_s7`, `diff_s3_s5`): tidak meningkatkan macro-F1; 3 konfigurasi ber-PCA turun melampaui std maksimum.

## 12. Hasil Pemeriksaan Visual
- Seluruh **25 halaman** PDF dirender menjadi gambar PNG (130 DPI) dan diperiksa satu per satu.
- Temuan pada putaran pertama (penomoran lanjutan di Bab 1.3/1.4/7.1/7.2, pemotongan kata `LinearDiscriminantAnalysis` di Tabel 4.1, perenggangan URL pada paragraf justify, pemisahan 3 baris akhir Tabel 5.5, dan header yatim Tabel 6.1) seluruhnya telah diperbaiki, dirender ulang, dan diverifikasi ulang bersih.
- Tidak ditemukan halaman kosong, gambar terpotong, tabel melampaui margin, atau nomor halaman yang salah/tebal pada Daftar Isi/Gambar/Tabel.

## 13. Hal yang Masih Membutuhkan Konfirmasi Anggota
1. **Lampiran C (Tabel L.2 — Log Penggunaan AI Generatif):** Baris **Gemini** masih ditandai `[perlu konfirmasi anggota]` karena tanggal dan rincian penggunaannya pada Lampiran A belum dikonfirmasi anggota (tidak dibuat-buat).
2. **File `README.md`:** NIM Radit (`12450115282`) dan NIM Rifan (`12450113215`) sudah lengkap di sampul dan Lampiran B laporan ini, namun di `README.md` repositori masih bertuliskan `(diisi)` — dapat disinkronkan oleh Rival saat merge PR.
3. **File backup lokal:** `laporan/LAPORAN_UAS_KELOMPOK04_DAFTAR_ISI.docx` dipertahankan utuh di lokal sebagai backup dan tidak ditimpa.
