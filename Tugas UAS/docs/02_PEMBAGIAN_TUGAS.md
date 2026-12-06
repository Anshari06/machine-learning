# 02 — Pembagian Tugas

Tugas dipecah jadi **12 tugas (T1–T12)** di papan bawah. Bisa dikerjakan:
- **Bareng:** satu orang pegang satu peran (A/B/C) sesuai tabel pemetaan di bagian 3.
- **Solo / siapa free:** ambil tugas mana pun yang statusnya **BELUM** dan semua **tergantung**-nya sudah **SELESAI**. Wajib urutan dependensi.

Peran A/B/C hanyalah *pemilik ideal* file — di mode siapa-free, siapa yang mulai duluan dia yang pegang. Satu orang boleh pegang banyak tugas; di mode solo, satu orang pegang semua.

## 1. Papan tugas (sumber kebenaran status)

Update kolom **Status** di sini DAN tabel status di README bagian 9 setiap selesai. Status: `BELUM` → `LARI` (sedang dikerjakan, tulis nama) → `SELESAI`.

| # | Tugas | Hasil (definition of done) | Tergantung | Peran ideal | Status | Dikerjakan |
|---|---|---|---|---|---|---|
| T1 | Repo & setup | Repo GitHub ada, struktur folder dibuat, `requirements.txt` terkunci versi, `data/bank-full.csv` sudah ditaruh di `data/` | — | A | BELUM | |
| T2 | `preprocess.py` | 4 fungsi sesuai spec bagian 4, `columns.json` + `categories.json` jadi, `X_train.shape` = (36168, 47) tercetak | T1 | A | BELUM | |
| T3 | EDA | `01_eda.ipynb`: distribusi kelas, unknown, `pdays=-1`, grafik untuk laporan | T1 | A | BELUM | |
| T4 | `model.py` | `build_cnn()` jalan dengan data dummy | T1 | B | BELUM | |
| T5 | `evaluate.py` | Metrik kelas-yes + AUC dari probabilitas + timer, simpan ROC & confusion matrix | T1 | B | BELUM | |
| T6 | Tuning S1 | 8 kombinasi jalan, `tuning.csv` jadi, `PARAMS` di `config.py` dikunci | T2, T4, T5 | B | BELUM | |
| T7 | `run_scenarios.py` | `run_scenario()` sesuai urutan wajib spec, S1–S6 selesai dalam satu sesi, `results.csv` 6 baris, artefak tiap skenario tersimpan | T6 | B | BELUM | |
| T8 | Pilih model terbaik | Aturan #12 README diterapkan, alasan 3–5 kalimat tertulis di `meta.json` | T7 | B | BELUM | |
| T9 | UI Streamlit | `app/app.py` jalan dengan artefak asli, lolos 5 input uji, jalan dari clone bersih di laptop lain | T2, T8 | C | BELUM | |
| T10 | Grafik & angka laporan | Semua gambar wajib dari `04_LAPORAN.md` bagian 5 jadi, angka diambil dari `results.csv` | T7 | C | BELUM | |
| T11 | Laporan | Semua bab terisi sesuai pembagian `04_LAPORAN.md`, review silang selesai | T3, T7, T9, T10 | C | BELUM | |
| T12 | Final & kumpul | Gerbang 6 `05_CHECKLIST.md` lolos semua, PDF diekspor, dikumpulkan | T11 | semua | BELUM | |

Urutan aman kalau solo: T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10 → T11 → T12.
Yang bisa paralel kalau bareng: T3 sebaiknya jalan bareng T2 (sama-sama punya A), T4/T5 paralel dengan T2/T3, T9 kerangka dummy bisa dibuat kapan saja tanpa menunggu artefak asli.

---

## 2. Fase 0 — Kickoff (sekali di awal, siapa saja yang pegang proyek)

- [ ] T1: repo, struktur, `requirements.txt` terkunci, dataset di `data/`.
- [ ] Kirim pertanyaan ke dosen/asisten (satu-satunya pertanyaan yang tersisa): *"Target akurasi > 85% berlaku untuk semua skenario, atau cukup minimal satu skenario?"* Simpan balasannya. (Metode 1D-CNN di data tabular sudah dianggap disetujui.)
- [ ] Cek **semua tab kelas (C1–C8)** di Google Sheets, bukan cuma tab sendiri. Aturan "beda kombinasi" berlaku antar kelompok dan antar kelas. Kalau ada yang kembar persis, ganti pasangan imbalanced. Cadangan: SMOTE+ROS, SMOTE-ENN+RUS, ROS+RUS.
- [ ] Perbaiki tabel Sheets: "Bank Marketing (bank-full.csv)" dan "Imbalanced 1: SMOTE, Imbalanced 2: RUS".
- [ ] Isi deadline di README.

Dokumen `01` dan `03` dibaca siapa pun yang akan ngoding, sebelum mulai.

---

## 3. Pemetaan peran (mode bareng)

Kalau mengerjakan bareng, gunakan pembagian ideal ini. Di mode solo/siapa-free abaikan tabel ini dan ikuti papan tugas di bagian 1.

| Peran | Pegang tugas | Memiliki file | Bergantung pada |
|---|---|---|---|
| **A — Data & Pipeline** | T1, T2, T3 | `src/preprocess.py`, `notebooks/01_eda.ipynb`, `tests/` (bagian preprocessing) | Tidak ada (mulai duluan) |
| **B — Model & Eksperimen** | T4, T5, T6, T7, T8 | `src/model.py`, `src/evaluate.py`, `src/run_scenarios.py`, `notebooks/02_experiments.ipynb` | Tugas A (untuk eksperimen penuh) |
| **C — UI & Laporan** | T9, T10, T11 | `app/app.py`, `report/`, `README.md` | Artefak B (untuk UI final), hasil A dan B (untuk laporan) |

T12 dikerjakan semua yang pegang proyek. Siapa pun yang mengambil tugas wajib membaca detail tugasnya di bagian 3a di bawah, bagian mana pun yang dia ambil.

### 3a. Detail tugas (berlaku untuk siapa pun yang pegangnya)

#### Detail T1–T3 (peran ideal: A — Data & Pipeline)

- [ ] **T1:** repo GitHub, struktur folder, kunci versi library (lihat `03_SPEC_CODING.md` bagian 2), taruh `bank-full.csv` di `data/`.
- [ ] **T2:** tulis `src/preprocess.py` sesuai kontrak di `03_SPEC_CODING.md` (bagian 4) + tes di `tests/test_pipeline.py` (bagian 8 spec). Hasilkan `columns.json` dan `categories.json`. **Kabari tim jumlah fitur setelah encoding** (harus 47).
- [ ] **T3:** `01_eda.ipynb`: distribusi kelas, statistik fitur numerik, jumlah `unknown` per kolom, catatan `pdays = -1`, grafik untuk laporan. Cek missing value dan dokumentasikan (hasil 0 NaN, `unknown` = kategori).
- [ ] Ablation `duration` (untuk laporan): jalankan dengan dan tanpa `duration` (model sederhana atau satu run CNN S1), catat AUC dan recall kelas "yes". Bisa dikerjakan kapan saja setelah T2.
- [ ] Setelah T7: bantu verifikasi tiap skenario — jumlah baris train setelah SMOTE/RUS masuk akal, test tidak berubah, validation tetap distribusi asli.
- [ ] **Selesai kalau:** semua tes lolos, siapa pun bisa memanggil fungsimu tanpa menebak apa pun, angka fitur di laporan cocok dengan kode.

#### Detail T4–T8 (peran ideal: B — Model & Eksperimen)

- [ ] **T4:** `src/model.py`: `build_cnn()`, uji dengan data dummy (`np.random.rand`).
- [ ] **T5:** `src/evaluate.py`: metrik kelas-yes (`pos_label=1, zero_division=0`), AUC dari probabilitas, timer, simpan ROC dan confusion matrix.
- [ ] **T6:** tuning di **S1 saja**, 8 kombinasi (spec bagian 4). Skor = `val_auc`, bukan skor test. Kunci `PARAMS` di `config.py`.
- [ ] **T7:** `run_scenarios.py` sesuai urutan wajib spec. Jalankan **S1–S6 dalam satu sesi Colab, satu mesin**, hyperparameter sama. Simpan artefak tiap skenario dan `results.csv`. Catat hardware di `meta.json`.
- [ ] **T8:** pilih model terbaik sesuai aturan #12 README. Tulis alasannya 3–5 kalimat di `meta.json`.
- [ ] Siapkan Colab GPU dan skrip tuning (Fase 1). Uji S1 end-to-end bersama pemegang T2 sebelum menjalankan S2–S6 (pastikan tidak ada error shape dan leakage).
- [ ] **Selesai kalau:** `results.csv` berisi 6 baris lengkap, artefak model terbaik siap dipakai (T9), hasil tuning terdokumentasi.

> **Hasil final yang masuk laporan harus dari satu sesi dan satu mesin**, apa pun yang mengerjakannya. Kalau tidak, perbandingan waktu komputasi antar skenario tidak adil.

#### Detail T9–T11 (peran ideal: C — UI & Laporan)

- [ ] **T9:** `app/app.py` sesuai spec bagian 9. Kerangka dengan model dummy bisa dibuat kapan saja (tidak perlu menunggu); final pakai artefak asli. Uji 5 input: 2 nasabah `yes` asli, 2 `no`, 1 ekstrem. Uji di laptop lain dari `git clone` bersih + `pip install -r requirements.txt` + `streamlit run app/app.py`. Screenshot untuk laporan.
- [ ] **T10:** semua gambar wajib dari `04_LAPORAN.md` bagian 5, angka diambil dari `results.csv` (jangan diketik ulang).
- [ ] **T11:** kerangka laporan sesuai `04_LAPORAN.md`, referensi (Moro dkk. 2014, DOI UCI), gabungkan bab dari semua penulis, review silang, ekspor PDF.
- [ ] Tulis `README.md` bagian setup dan cara jalan UI.
- [ ] **Selesai kalau:** UI jalan di laptop yang bukan milik pembuatnya, laporan PDF utuh, tidak ada angka di laporan yang beda dari `results.csv`.

---

## 4. Serah-terima (kontrak antar peran)

| Dari → Ke | Apa | Format | Kapan |
|---|---|---|---|
| T2 (A) → T7, T9 | `preprocess.py` dan jumlah fitur | Merge ke `main` + pesan di grup | Sebelum T6 |
| T2 (A) → T9 | `columns.json`, `categories.json` | File di `artifacts/` | Sebelum T6 |
| T8 (B) → T9 | Artefak skenario terbaik (`model.keras`, `scaler.joblib`, `pca.joblib` jika ada) | Folder `artifacts/Sx/` | Setelah T8 |
| T7 (B) → T9, T10, T11 | `results.csv`, kurva, ROC, confusion matrix | `artifacts/` | Setelah T7 |
| T3 (A) → T11 | Grafik EDA, tabel distribusi kelas, ablation `duration` | Gambar/CSV | Sebelum T11 |

Sampai artefak asli ada, C pakai **model dummy** dengan format file yang sama, jadi tidak perlu menunggu.

---

## 5. Jadwal (isi tanggal setelah deadline diketahui)

| Fase | Isi | Target selesai |
|---|---|---|
| 0 | T1 + kickoff | ........ |
| 1 | T2, T3, T4, T5 (+ kerangka T9) | ........ |
| 2 | T6, T7, T8 | ........ |
| 3 | T9 final, T10 | ........ |
| 4 | T11, T12 | ........ |

Fase 2 paling sering molor (training enam skenario). Sisakan buffer minimal 20% waktu.

---

## 6. Aturan Git

- Jangan push langsung ke `main`. Pakai branch: `a/preprocess`, `b/model`, `c/app`.
- Merge ke `main` setelah satu orang lain melihat sekilas.
- Commit kecil dan sering, pesan jelas (`preprocess: tambah split validasi`).
- Jangan commit `.venv/`, `__pycache__/`, atau output besar yang tidak perlu. Model `.keras` dan `.joblib` boleh masuk karena ukurannya kecil.
- Jangan simpan dataset, model, atau notebook di Google Drive yang hampir penuh. Kode dan artefak di GitHub.

---

## 7. Kalau ada yang macet

1. Macet lebih dari 30 menit → tanya di grup dengan: apa yang dikerjakan, pesan error lengkap, dan apa yang sudah dicoba.
2. Perubahan yang mengenai kontrak fungsi atau keputusan terkunci → **bicarakan dengan semua yang pegang proyek dulu**, update `03_SPEC_CODING.md` atau `README.md`, baru ubah kode.
3. Kalau kode dari AI tidak jalan atau hasilnya aneh → jangan "memperbaiki" asal. Cek terhadap spec, lalu minta AI memperbaiki dengan menyebut aturan yang dilanggar.
