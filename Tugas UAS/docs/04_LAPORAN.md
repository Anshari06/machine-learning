# 04 — Kerangka Laporan

Laporan akhir berbentuk PDF. C menyatukan, tapi **tiap orang menulis bagiannya sendiri**. Semua angka diambil dari `artifacts/results.csv`, jangan diketik ulang dari ingatan.

---

## 1. Struktur laporan

| Bab | Isi | Penulis utama |
|---|---|---|
| Halaman judul | Judul, kelompok, nama dan NIM, mata kuliah | C |
| 1. Pendahuluan | Latar belakang, tujuan, pertanyaan penelitian (lihat `01_TUJUAN_DAN_KONSEP.md` bagian 3) | C |
| 2. Dataset | Sumber, ukuran, deskripsi fitur, distribusi kelas, **input fitur dan output fitur** | A |
| 3. Pra-pemrosesan | Cek missing value, `unknown`, `pdays = -1`, keputusan `duration`, encoding, MinMaxScaler, split | A |
| 4. Ekstraksi fitur (PCA) | Alasan, jumlah komponen untuk 95% variansi, grafik explained variance, fitur sebelum/sesudah | A |
| 5. Penanganan imbalanced | SMOTE dan RUS: cara kerja, distribusi kelas sebelum/sesudah, jumlah baris train | A |
| 6. Arsitektur dan hyperparameter tuning | Diagram arsitektur, tabel 8 kombinasi tuning dan skornya, hyperparameter terkunci, alasan | B |
| 7. Hasil eksperimen | Proses training (kurva loss/AUC), proses testing, metrik tiap skenario, ROC, confusion matrix, waktu komputasi | B |
| 8. Tabel perbandingan S1–S6 | Satu tabel besar dari `results.csv` | B (angka), C (layout) |
| 9. Antarmuka (UI/UX) | Screenshot, alur inferensi, cara menjalankan, model yang dipakai dan alasannya | C |
| 10. Analisis | Lihat bagian 3 di bawah | Bertiga |
| 11. Kesimpulan dan keterbatasan | Ringkas, jujur | C |
| Daftar pustaka | Moro, Cortez, Rita (2014); DOI UCI; dokumentasi library | C |
| Lampiran | Link repo, hasil ablation `duration`, tabel tuning lengkap | A, B |

---

## 2. Isi minimum yang diminta soal (centang sebelum kumpul)

- [ ] Input fitur dan output fitur
- [ ] Hyperparameter tuning
- [ ] Hasil seluruh tahapan: pra-pemrosesan, ekstraksi fitur, proses training, proses testing
- [ ] Tabel perbandingan hasil evaluasi S1 sampai S6
- [ ] Hasil antarmuka (UI/UX)
- [ ] Analisis pengaruh ekstraksi fitur, penanganan imbalanced, dan efisiensi waktu komputasi

---

## 3. Poin analisis yang wajib ada

Tiap poin harus **menunjuk angka spesifik** dari tabel, bukan opini kosong.

1. **Jebakan akurasi.** Model "tebak `no` semua" mendapat ±88,3%. Tunjukkan bahwa akurasi S1 hanya sedikit di atas itu, sehingga akurasi tidak menjelaskan kualitas model.
2. **SMOTE vs RUS.** Bandingkan recall kelas "yes", AUC, dan akurasi di S1 vs S3 vs S4. Jelaskan trade-off recall naik / akurasi turun.
3. **Pengaruh PCA.** Bandingkan S1 vs S2: jumlah fitur turun berapa, waktu training berubah berapa, AUC/recall berubah berapa.
4. **Kombinasi PCA + resampling.** Bandingkan S3/S4 vs S5/S6. Sinergi atau saling mengganggu?
5. **Kenapa PCA bisa merugikan Conv1D.** Komponen PCA saling tegak lurus dan diurutkan menurut variansi, sehingga struktur "fitur bertetangga" yang diasumsikan kernel tidak ada. Hubungkan dengan hasil S2/S5/S6 (jika data mendukung; kalau tidak, tulis bahwa dugaan ini tidak terbukti).
6. **Efisiensi waktu.** Bandingkan `train_time_s` dan `test_time_s`. RUS mengecilkan data train (lebih cepat), SMOTE membesarkannya (lebih lambat), PCA mengecilkan dimensi. Cocokkan dengan angka.
7. **Keterbatasan SMOTE di S3.** Kolom biner hasil one-hot menerima nilai pecahan. Di S5 masalah ini hilang karena fitur sudah kontinu.
8. **Dampak `duration`.** Tampilkan ablation (dengan vs tanpa): AUC dan recall kelas "yes". Jelaskan kenapa tetap dibuang (tidak tersedia saat prediksi).
9. **Keterbatasan CNN di data tabular** dan perbandingan konseptual dengan model berbasis pohon.
10. **Pemilihan model untuk UI.** Sebutkan aturan (AUC → recall → waktu), skenario terpilih, dan angkanya.

### Kalimat yang aman dan yang jangan dipakai

| Pakai | Jangan pakai |
|---|---|
| "Recall naik dengan akurasi turun adalah trade-off yang diharapkan dari penanganan imbalanced." | "Akurasi turun menandakan model belajar." |
| "PCA diduga merusak struktur lokal yang dipakai Conv1D; hasil S5/S6 mendukung/tidak mendukung dugaan ini." | "PCA pasti jelek untuk CNN." |
| "Skenario X memiliki AUC tertinggi (0,xxx), selisih 0,00x dari skenario Y." | "Skenario X paling bagus." (tanpa angka) |
| "Hasil berasal dari satu seed, sehingga selisih kecil bisa dipengaruhi noise." | Mengklaim selisih 0,001 sebagai bukti. |

---

## 4. Template tabel perbandingan (bab 8)

| Skenario | PCA | Resampling | Fitur masuk | Akurasi | Presisi | Recall | F1 | AUC | Train (s) | Test (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 Baseline | tidak | tidak | | | | | | | | |
| S2 PCA | ya | tidak | | | | | | | | |
| S3 SMOTE | tidak | SMOTE | | | | | | | | |
| S4 RUS | tidak | RUS | | | | | | | | |
| S5 PCA+SMOTE | ya | SMOTE | | | | | | | | |
| S6 PCA+RUS | ya | RUS | | | | | | | | |

Presisi, recall, dan F1 adalah untuk kelas "yes". Cetak tebal nilai terbaik per kolom. Tambahkan catatan: "Semua skenario dijalankan di sesi dan hardware yang sama (...)".

Tabel tuning (bab 6):

| lr | batch | dropout | val AUC terbaik | epoch berjalan |
|---|---|---|---|---|
| | | | | |

---

## 5. Gambar yang wajib ada

- Distribusi kelas (sebelum dan sesudah SMOTE/RUS).
- Explained variance kumulatif PCA, dengan garis 95%.
- Diagram arsitektur 1D-CNN.
- Kurva training (loss dan AUC, train vs val) untuk minimal S1 dan satu skenario resampling.
- ROC dari keenam skenario (satu grafik gabungan lebih informatif).
- Confusion matrix model terbaik.
- Bar chart perbandingan recall dan AUC antar skenario.
- Bar chart waktu training dan testing antar skenario.
- Screenshot UI (input, hasil prediksi).

---

## 6. Aturan penulisan

1. Setiap tabel dan gambar punya nomor dan keterangan, dan **disebut di teks**.
2. Angka konsisten: jumlah fitur (15 input, 47 setelah encoding), jumlah baris, nama skenario.
3. Tulis keterbatasan dengan jelas. Itu menambah nilai, bukan menguranginya.
4. Review silang sebelum ekspor: A baca bagian B, B baca bagian C, C baca bagian A.
5. Setelah ekspor PDF, buka dan cek: gambar tidak terpotong, tabel tidak keluar halaman, nomor halaman benar.
6. Jelaskan pembagian data di bab 3: split 80% train / 20% test sesuai soal; 10% dari bagian train dipakai sebagai validation untuk early stopping dan tuning (jadi model benar-benar dilatih di sekitar 72% data). Test tetap 20% dan tidak disentuh.
