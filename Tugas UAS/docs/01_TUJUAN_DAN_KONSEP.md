# 01 — Tujuan dan Konsep

Dokumen ini menjawab: kita bikin apa, buat apa, dan konsep apa yang wajib dipahami semua anggota.

---

## 1. Masalahnya

Sebuah bank di Portugal menelepon nasabah untuk menawarkan **deposito berjangka** (2008–2010). Data tiap panggilan dicatat bersama hasilnya: nasabah berlangganan (`yes`) atau tidak (`no`).

Tugas model: **dari data nasabah dan konteks kampanye, tebak `yes` atau `no`.**

- Sumber: Moro, Cortez, Rita (2014), UCI Machine Learning Repository, lisensi CC BY 4.0.
- Ukuran: 45.211 baris, 16 fitur, 1 target.
- Distribusi target: 39.922 `no` dan 5.289 `yes` (±88,3% : 11,7%).
- 9 fitur kategorikal: job, marital, education, default, housing, loan, contact, month, poutcome.
- 7 fitur numerik: age, balance, day, duration, campaign, pdays, previous.

---

## 2. Tujuan UAS ini

1. Membangun pipeline ML yang **benar secara metodologi** (tanpa kebocoran data).
2. Mengukur **pengaruh PCA** dan **penanganan imbalanced data** terhadap performa 1D-CNN.
3. Membandingkan **efisiensi waktu komputasi** antar skenario.
4. Membuat **UI** yang memakai model terbaik.
5. Menulis **laporan analisis** yang jujur, termasuk keterbatasan.

Nilai tidak ditentukan oleh siapa yang punya akurasi paling tinggi. Nilai ditentukan oleh pipeline yang benar, perbandingan yang adil, dan analisis yang masuk akal.

---

## 3. Pertanyaan yang harus terjawab di laporan

1. Apakah PCA membantu atau merugikan 1D-CNN di data ini? (bandingkan S1 vs S2)
2. SMOTE vs RUS: mana yang lebih menaikkan recall kelas "yes", dan berapa akurasi yang dikorbankan? (S1 vs S3 vs S4)
3. Apakah PCA + resampling saling menguatkan atau saling mengganggu? (S3/S4 vs S5/S6)
4. Bagaimana pengaruh semua itu terhadap waktu training dan testing?
5. Seberapa besar `duration` membantu, dan kenapa tetap kita buang? (ablation singkat)

---

## 4. Konsep yang harus dipahami

### 1D-CNN di data tabular
CNN tidak harus untuk gambar. Conv2D menggeser filter di atas matriks 2D (piksel). **Conv1D menggeser filter di atas deretan 1D**, jadi cocok untuk sinyal, teks, time series, dan satu baris data tabular (satu nasabah = satu deretan angka).
Keterbatasan yang harus diakui di laporan: kernel mengandalkan "fitur bertetangga saling berhubungan", padahal urutan kolom tabel itu sembarang. Model berbasis pohon (XGBoost, Random Forest) biasanya lebih unggul di data begini. Kita tetap pakai CNN karena soal mewajibkannya.

### One-hot encoding
Kolom teks (misal `job = "technician"`) diubah jadi kolom 0/1 per kategori. Wajib dilakukan sebelum MinMaxScaler dan PCA, karena keduanya tidak bisa memproses string. Kolom biner `default`, `housing`, `loan` cukup di-map yes→1, no→0.

### MinMaxScaler
Mengubah tiap fitur ke rentang 0–1. Dipasang (`fit`) hanya di data train, lalu dipakai (`transform`) untuk validation dan test. Kalau di-fit di semua data, informasi test bocor ke training.

### PCA (Principal Component Analysis)
Mengganti fitur asli dengan komponen baru yang saling tegak lurus, diurutkan dari yang paling banyak membawa variansi. Kita ambil komponen sampai variansi kumulatif 95%.
Efek yang perlu dianalisis: jumlah fitur turun (training bisa lebih cepat), tapi komponen tidak punya makna "tetangga" untuk Conv1D, jadi performa bisa turun.

### Imbalanced data
Kelas "yes" cuma ±11,7%. Model bisa "pintar-pintaran" dengan menebak `no` terus.
- **SMOTE**: membuat sampel sintetis kelas minoritas dengan menginterpolasi tetangga terdekat. Data train **bertambah**, training lebih lama.
  Catatan: di S3 (SMOTE di data hasil one-hot) kolom biner bisa dapat nilai pecahan (misal 0,7). Itu bukan nilai valid, tulis sebagai keterbatasan. Di S5 (SMOTE setelah PCA) semua fitur sudah kontinu, jadi masalah ini tidak ada.
- **RUS (Random Under-Sampling)**: membuang sampel kelas mayoritas secara acak sampai seimbang. Data train **menyusut**, training lebih cepat, tapi informasi hilang.
- Resampling **hanya untuk data train**. Validation dan test tetap berdistribusi asli.

### Metrik
| Metrik | Arti | Kenapa penting di sini |
|---|---|---|
| Akurasi | Persentase tebakan benar | Menyesatkan: "tebak no semua" dapat 88,3% |
| Presisi (kelas yes) | Dari yang ditebak "yes", berapa yang benar | Mengukur salah tebak (telepon sia-sia) |
| Recall (kelas yes) | Dari semua "yes" asli, berapa yang tertangkap | Mengukur nasabah potensial yang terlewat |
| F1 | Rata-rata harmonik presisi dan recall | Ringkasan keseimbangan |
| AUC/ROC | Kemampuan memisahkan dua kelas di semua threshold | **Metrik utama pemilihan model**, tidak bergantung threshold |
| Waktu training/testing | Lama `fit` dan lama `predict` | Wajib oleh soal |

Pola yang **diharapkan** di S3–S6: akurasi turun, recall naik. Itu trade-off yang wajar dari penanganan imbalanced, bukan bug. Kalimat aman di laporan: *"recall naik dengan akurasi turun adalah trade-off yang diharapkan."* Jangan tulis "akurasi turun tanda model belajar".

### Data leakage (kebocoran data)
Informasi dari data test masuk ke proses training, sehingga hasil terlihat bagus tapi palsu. Sumber umum:
- scaler/PCA di-fit sebelum split,
- SMOTE dijalankan sebelum split (sampel sintetis dari data yang nanti jadi test),
- memilih hyperparameter atau skenario terbaik berdasarkan skor test.

### Validation set vs test set
- **Validation**: dipotong dari train, dipakai untuk early stopping dan tuning.
- **Test**: disentuh **sekali** di akhir untuk melaporkan hasil.
Jangan pakai `validation_split` bawaan Keras: ia mengambil ujung array tanpa diacak, dan setelah SMOTE ujung itu berisi data sintetis, jadi validasinya rusak.

### Fitur `duration`
Lama telepon terakhir (detik). Sangat prediktif, tapi baru diketahui setelah telepon selesai, jadi tidak tersedia saat model dipakai memprediksi. Kita **buang**. Di laporan, tunjukkan ablation (dengan vs tanpa `duration`) untuk menunjukkan seberapa besar dampaknya.

### `pdays = -1` dan `unknown`
- `pdays = -1` artinya nasabah belum pernah dikontak di kampanye sebelumnya (mayoritas data). Nilainya dibiarkan, tapi dijelaskan di laporan.
- `unknown` di `job`, `education`, `contact`, `poutcome` adalah missing value terselubung. Langkah "Cek Missing Value" akan melaporkan 0 NaN. Tulis apa adanya dan nyatakan bahwa `unknown` diperlakukan sebagai kategori tersendiri.

---

## 5. Yang BUKAN tujuan kita

- Mengalahkan model terbaik di dunia untuk dataset ini.
- Tuning habis-habisan di semua skenario (cukup 8 kombinasi di S1).
- Menyembunyikan hasil yang jelek. Hasil jelek yang dijelaskan dengan benar lebih bernilai daripada hasil bagus yang bocor.

---

## 6. Keterbatasan yang harus muncul di laporan

1. Conv1D di data tabular secara konsep lemah, dan PCA memperburuknya.
2. SMOTE di data hasil one-hot (S3) menghasilkan nilai pecahan di kolom biner.
3. Hyperparameter dituning di S1 lalu dipakai ulang di S2–S6, jadi belum tentu optimal untuk skenario lain.
4. Hasil satu seed. Perbedaan kecil antar skenario bisa jadi noise.
5. `duration` dibuang, sehingga hasil lebih realistis tapi lebih rendah.
6. Waktu komputasi bergantung hardware (Colab GPU), jadi hanya bisa dibandingkan antar skenario di sesi yang sama.
