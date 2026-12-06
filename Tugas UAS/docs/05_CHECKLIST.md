# 05 — Checklist

> Gerbang bukan pengganti urutan T1–T12. Kerjakan tugas dulu, lalu centang gerbang yang sesuai sebelum lanjut.

Centang di sini (atau salin ke issue GitHub). Tiap gerbang punya status; jangan lanjut ke tahap berikutnya sebelum gerbangnya lolos. Progres tugas (siapa ngerjain apa) ada di papan tugas `02_PEMBAGIAN_TUGAS.md`; checklist ini soal **kualitas teknis**, bukan pembagian kerja.

| Gerbang | Status | Dicek oleh | Tanggal |
|---|---|---|---|
| 1 — Sebelum menulis kode | BELUM | | |
| 2 — Setelah preprocessing | BELUM | | |
| 3 — Sebelum tuning & eksperimen final | BELUM | | |
| 4 — Eksperimen final | BELUM | | |
| 5 — UI | BELUM | | |
| 6 — Sebelum kumpul | BELUM | | |

---

## Gerbang 1 — Sebelum menulis kode

- [x] Metode 1D-CNN di data tabular: **dianggap disetujui, tidak perlu konfirmasi**
- [ ] Jawaban dosen/asisten: target akurasi > 85% semua skenario atau minimal satu — jawabannya menentukan strategi S3-S6
- [ ] Tab C1–C8 di Sheets sudah dicek, tidak ada kombinasi metode yang sama persis
- [ ] Tabel Sheets sudah diperbaiki ("bank-full.csv", "Imbalanced 1: SMOTE, Imbalanced 2: RUS")
- [ ] Peran dan deadline sudah diisi di `README.md` (di mode solo: minimal deadline)
- [ ] Repo GitHub ada, semua yang pegang proyek punya akses
- [ ] Versi library sudah dikunci di `requirements.txt` (hasil `print` versi dari Colab/venv yang dipakai)

## Gerbang 2 — Setelah preprocessing, sebelum model

- [ ] `X_train.shape` dicetak dan jumlah fitur = 47 (kalau tidak, penyebabnya sudah dipahami)
- [ ] `len(X_train) == 36168`, `len(X_test) == 9043`
- [ ] Proporsi kelas "yes" di train dan test ±11,7%
- [ ] Tidak ada NaN, semua kolom `float32`
- [ ] `duration` tidak ada di kolom
- [ ] `scaler` dan `pca` di-fit hanya di train (tes lolos)
- [ ] `columns.json` dan `categories.json` tersimpan
- [ ] `pytest -q` lolos semua

## Gerbang 3 — Sebelum tuning dan eksperimen final

- [ ] Validation set diambil dari train **sebelum** resampling dan dikirim lewat `validation_data` (bukan `validation_split`)
- [ ] `monitor='val_auc'`, `mode='max'`, `metrics=[AUC(name='auc')]`
- [ ] Precision, recall, f1 dihitung untuk kelas 1 dengan `pos_label=1, zero_division=0`
- [ ] AUC dihitung dari probabilitas, bukan label
- [ ] `test_time_s` hanya mengukur `predict`; `train_time_s` hanya mengukur `fit`
- [ ] S1 end-to-end berjalan tanpa error
- [ ] Dua run S1 dengan seed sama memberi hasil yang dekat (GPU bisa beda sedikit, itu wajar)
- [ ] Tuning hanya dijalankan di S1, 8 kombinasi, dengan protokol validasi yang sama dengan skenario lain
- [ ] `PARAMS` terkunci dan tidak diubah lagi setelah ini

## Gerbang 4 — Eksperimen final

- [ ] S1–S6 dijalankan **dalam satu sesi Colab, satu mesin**
- [ ] Hardware tercatat di `meta.json`
- [ ] `results.csv` berisi 6 baris lengkap
- [ ] `n_test` identik di keenam baris
- [ ] `n_val` kurang lebih sama di keenam baris dan distribusi val tetap asli
- [ ] Di S3/S5, `n_fit` naik dibanding S1; di S4/S6, `n_fit` turun
- [ ] Artefak tiap skenario tersimpan (`model.keras`, `scaler.joblib`, `pca.joblib` bila ada, `roc.png`, `confusion_matrix.png`, `history.csv`, `metrics.json`)
- [ ] Akurasi > 85% dicek per skenario sesuai jawaban dosen. Soal hanya menulis "Akurasi minimal > 85%" di ketentuan umum. Kalau S3-S6 di bawah target karena resampling, catat angkanya dan jelaskan di analisis (jangan diutak-atik pakai skor test)
- [ ] Tidak ada model yang dilatih ulang setelah melihat skor test
- [ ] Model terbaik dipilih dengan aturan #12 README, alasannya tertulis di `meta.json`

## Gerbang 5 — UI

- [ ] UI memakai artefak skenario terbaik
- [ ] Alur inferensi sama dengan pipeline training (map biner → one-hot → reindex → scaler → PCA bila dipakai → model)
- [ ] 5 input uji dicoba: 2 "yes" asli, 2 "no" asli, 1 ekstrem. Hasil masuk akal
- [ ] Input tidak valid ditangani dengan pesan, bukan crash
- [ ] Diuji dari `git clone` bersih di **laptop yang berbeda dari yang membuat UI**: `pip install -r requirements.txt` lalu `streamlit run app/app.py`
- [ ] Screenshot untuk laporan sudah diambil

## Gerbang 6 — Sebelum kumpul

**Kode**
- [ ] Notebook bisa **Restart & Run All** tanpa error
- [ ] Tidak ada path absolut, tidak ada sel yang bergantung pada urutan manual
- [ ] Waktu training dan testing tercatat di setiap skenario

**Laporan**
- [ ] Semua 6 butir minimum dari soal terpenuhi (`04_LAPORAN.md` bagian 2)
- [ ] Semua poin analisis wajib ada dan menunjuk angka
- [ ] Setiap angka di laporan sama dengan `results.csv`
- [ ] Jumlah fitur konsisten di seluruh laporan (15 input, 47 setelah encoding)
- [ ] Keterbatasan ditulis (CNN di tabular, SMOTE di one-hot, satu seed, `duration` dibuang)
- [ ] Review silang selesai
- [ ] PDF dibuka dan dicek: gambar, tabel, nomor halaman

**Pengumpulan**
- [ ] File kode (`.ipynb`/`.py`)
- [ ] UI (Streamlit) beserta cara menjalankan
- [ ] Laporan `.pdf`
- [ ] Semua yang pegang proyek paham seluruh alur dan bisa menjawab pertanyaan asisten tentang bagian mana pun

---

## Tabel risiko cepat

| Gejala | Kemungkinan penyebab | Cek |
|---|---|---|
| `val_auc` aneh, error satu kelas | Validasi diambil dari ujung array setelah SMOTE | Pastikan pakai `validation_data` dari split sebelum resampling |
| Akurasi 100% atau mendekati | Kebocoran data atau `duration` ikut | Cek urutan split, cek kolom |
| Presisi/recall 0 | Model menebak satu kelas, atau `zero_division` menutupi masalah | Lihat confusion matrix dan probabilitas |
| Hasil S2 jauh beda dari S1 tanpa alasan | PCA di-fit sebelum split, atau bug reshape | Jalankan tes PCA, cek `Xtr.shape` |
| Waktu antar skenario tidak masuk akal | Sesi/mesin berbeda, atau GPU belum "hangat" | Jalankan semua di satu sesi, buang run pertama sebagai pemanasan |
| UI error "shape mismatch" | `columns.json` tidak dipakai, atau PCA dilewati | Cek reindex dan apakah skenario terbaik memakai PCA |
| UI jalan di laptop C tapi tidak di laptop lain | Versi library beda, path absolut | Cek `requirements.txt`, uji dari clone bersih |
| Semua skenario S3–S6 akurasi < 85% | Efek resampling (wajar) | Pastikan S1/S2 memenuhi target dan jelaskan trade-off di analisis |
