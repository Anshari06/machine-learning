# UAS Praktikum ML — Bagian II (Kelompok 1)

**Klasifikasi nasabah bank dengan 1D-CNN, membandingkan 6 skenario (baseline, PCA, SMOTE, RUS, PCA+SMOTE, PCA+RUS).**

Baca file ini dulu. Setelah itu baca dokumen di `docs/` sesuai peranmu (lihat "Peta dokumen").

---

## 1. Ringkasan 30 detik

| Pertanyaan | Jawaban |
|---|---|
| Kita bikin apa? | Model yang memprediksi apakah seorang nasabah bank akan berlangganan deposito berjangka (`yes`/`no`) dari data kampanye telemarketing. |
| Dataset | Bank Marketing (UCI, ID 222), file `bank-full.csv`: 45.211 baris, 16 fitur + target `y`. Kelas "yes" cuma ±11,7%. |
| Metode | 1D-CNN. Ekstraksi fitur: PCA. Penanganan imbalanced: SMOTE (Imbalanced 1) dan RUS (Imbalanced 2). Satu metode per skenario, **tidak digabung**. |
| Kenapa 6 skenario? | Soal mewajibkan perbandingan. Tiap skenario mengubah satu hal (PCA, resampling) supaya pengaruhnya bisa diukur. |
| Yang dikumpulkan | (1) Kode `.ipynb`/`.py`, (2) UI Streamlit memakai model terbaik, (3) Laporan `.pdf`. |
| Yang dinilai | Pipeline yang benar (tanpa kebocoran data), perbandingan 6 skenario, analisis yang jujur, waktu komputasi, UI yang jalan. |
| Yang BUKAN tujuan | Mengejar akurasi setinggi mungkin. Baseline "tebak no semua" sudah 88,3%. Fokus kita recall kelas "yes" dan AUC. |

Link dataset: https://archive.ics.uci.edu/dataset/222/bank (file `bank-full.csv` di dalam `bank.zip`). Dibaca dengan `sep=';'`.

---

## 2. Cara kerja: bisa bareng, bisa solo, bisa "siapa free"

Tugas dibagi per **file/peran (A/B/C)**, bukan per orang. Ada dua mode:

- **Mode bareng:** satu orang satu peran, tulis nama di tabel bawah. Ikuti fase di `02_PEMBAGIAN_TUGAS.md`.
- **Mode solo / siapa free:** abaikan pembagian orang. Ambil tugas dari **papan tugas** (`02_PEMBAGIAN_TUGAS.md` bagian 1) yang statusnya BELUM dan dependensinya sudah SELESAI. Kalau mengerjakan sendirian, ikuti urutan T1 → T12 yang tertera di sana.

Aturan satu-satunya yang tidak boleh dilanggar: update status di papan tugas dan di bagian 9 README setiap kali selesai/ambil tugas, supaya orang lain (atau dirimu besok) tahu lanjut dari mana.

| Pemilik file | Fokus | Nama (mode bareng) |
|---|---|---|
| **A — Data & Pipeline** | EDA, preprocessing, PCA, SMOTE/RUS | ........ |
| **B — Model & Eksperimen** | 1D-CNN, tuning, jalankan 6 skenario, metrik dan waktu | ........ |
| **C — UI & Laporan** | Streamlit, kerangka dan penyatuan laporan, README | ........ |

Anggota kelompok: Diaul Haq (434241074), Muhammad Anshari Shidqi (434241075), Putri Atika Mahardika Dewi (434241080).

Semua anggota wajib paham seluruh alur. Asisten bisa nanya siapa saja, di bagian mana saja.

Deadline dari dosen: ........ (isi sekarang, semua jadwal dihitung mundur dari sini)

---

## 3. Keputusan terkunci (jangan diubah tanpa sepakat semua yang mengerjakan)

| # | Keputusan | Nilai |
|---|---|---|
| 1 | Dataset | `bank-full.csv` |
| 2 | Target | `y`: `no`=0, `yes`=1 |
| 3 | Kolom `duration` | **Dibuang di semua skenario.** Alasan: durasi telepon baru diketahui setelah telepon selesai, jadi tidak tersedia saat prediksi. Sisa: 15 fitur input. |
| 4 | Split | 80/20, `stratify=y`, `random_state=42` |
| 5 | Validation set | 10% dari train, `stratify`, diambil **sebelum** resampling |
| 6 | Seed | 42 di semua tempat |
| 7 | PCA | `n_components=0.95`, fit hanya di train |
| 8 | Imbalanced 1 / 2 | SMOTE / RUS (satu per skenario) |
| 9 | Arsitektur | 2 blok Conv1D (64 → 128) + BatchNorm + Dropout + Dense(64) + Sigmoid |
| 10 | Early stopping | `monitor='val_auc'`, `mode='max'`, patience 7 |
| 11 | Tuning | Hanya di S1, 8 kombinasi, hasil dikunci untuk S2–S6 |
| 12 | Model terbaik (untuk UI) | AUC tertinggi. Selisih < 0,005 → recall kelas "yes" lebih tinggi. Masih seri → `test_time_s` lebih kecil. **Bukan akurasi.** |
| 13 | Threshold klasifikasi | 0,5 |

Detail teknis semua keputusan ada di `docs/03_SPEC_CODING.md`.

---

## 4. Enam skenario

| Skenario | Alur | PCA | Resampling |
|---|---|---|---|
| S1 Baseline | Cek missing → MinMaxScaler → 1D-CNN → Evaluasi | tidak | tidak |
| S2 Ekstraksi fitur | Cek missing → MinMaxScaler → PCA → 1D-CNN → Evaluasi | ya | tidak |
| S3 Imbalanced 1 | Cek missing → MinMaxScaler → SMOTE → 1D-CNN → Evaluasi | tidak | SMOTE |
| S4 Imbalanced 2 | Cek missing → MinMaxScaler → RUS → 1D-CNN → Evaluasi | tidak | RUS |
| S5 PCA + Imbalanced 1 | Cek missing → MinMaxScaler → PCA → SMOTE → 1D-CNN → Evaluasi | ya | SMOTE |
| S6 PCA + Imbalanced 2 | Cek missing → MinMaxScaler → PCA → RUS → 1D-CNN → Evaluasi | ya | RUS |

Metrik wajib: akurasi, presisi, recall, AUC/ROC, waktu training, waktu testing.

---

## 5. Peta dokumen

| File | Isi | Siapa wajib baca |
|---|---|---|
| `README.md` | Ringkasan, keputusan terkunci, status | Semua |
| `docs/01_TUJUAN_DAN_KONSEP.md` | Tujuan, pertanyaan penelitian, penjelasan konsep (CNN tabular, PCA, SMOTE, metrik, leakage) | Semua |
| `docs/02_PEMBAGIAN_TUGAS.md` | **Papan tugas T1–T12 dengan status**, detail tiap tugas, serah-terima, jadwal, aturan Git | Semua |
| `docs/03_SPEC_CODING.md` | Spesifikasi teknis ketat untuk menulis kode (juga untuk AI coder) | Wajib siapa pun yang ngoding, C baca bagian UI |
| `docs/04_LAPORAN.md` | Kerangka laporan, pembagian bab, poin analisis | Semua |
| `docs/05_CHECKLIST.md` | Status gerbang kualitas teknis + checklist anti-kebocoran, sebelum eksperimen final, sebelum kumpul | Semua |

Urutan baca: README → 01 → 02 → 03 (kalau ngoding) → 05 sebelum menjalankan eksperimen final.

---

## 6. Struktur repo

```
uas-ml-bagian2/
├── README.md
├── requirements.txt
├── data/
│   └── bank-full.csv
├── docs/                    # dokumen ini
├── src/
│   ├── preprocess.py        # A
│   ├── model.py             # B
│   ├── evaluate.py          # B
│   └── run_scenarios.py     # B
├── tests/
│   └── test_pipeline.py     # A dan B (tes anti-kebocoran)
├── notebooks/
│   ├── 01_eda.ipynb         # A
│   └── 02_experiments.ipynb # B (memanggil src/, tidak menulis ulang logika)
├── artifacts/
│   ├── columns.json         # urutan kolom setelah encoding
│   ├── categories.json      # opsi kategori untuk dropdown UI
│   ├── meta.json            # seed, versi library, hardware, skenario terbaik
│   ├── results.csv          # tabel hasil S1–S6
│   └── S1/ ... S6/          # model.keras, scaler.joblib, pca.joblib, roc.png, dst
├── app/
│   └── app.py               # C (Streamlit)
└── report/                  # C menyatukan
```

---

## 7. Setup cepat

```bash
git clone <url-repo>
cd uas-ml-bagian2
python -m venv .venv
# Windows: .venv\Scripts\activate    |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Eksperimen final dijalankan di Google Colab dengan GPU. **Semua 6 skenario final dijalankan di satu sesi dan satu mesin yang sama**, supaya perbandingan waktu komputasi adil.

---

## 8. Aturan emas

1. **Split dulu, baru yang lain.** Scaler, PCA, SMOTE, RUS tidak boleh menyentuh data test.
2. **Pilih model terbaik pakai AUC dan recall kelas "yes", bukan akurasi.**
3. **Satu `run_scenario()` dipanggil enam kali.** Dilarang copy-paste kode per skenario.
4. **Hyperparameter sama di S2–S6.** Yang berubah hanya PCA dan resampling.
5. **Angka di laporan harus sama persis dengan `artifacts/results.csv`.**

---

## 9. Status progres

Update bagian ini tiap kali tugas selesai. Checklist teknis per tahap ada di `docs/05_CHECKLIST.md`; papan tugas (siapa ngerjain apa, status BELUM/LARI/SELESAI) ada di `02_PEMBAGIAN_TUGAS.md`.

### Status: belum ada yang dikerjakan

| Tugas (lihat papan tugas di `02`) | Status | Dikerjakan | Catatan |
|---|---|---|---|
| T1 Repo & setup | BELUM | | |
| T2 Preprocessing | BELUM | | |
| T3 EDA | BELUM | | |
| T4 Model | BELUM | | |
| T5 Evaluasi | BELUM | | |
| T6 Tuning S1 | BELUM | | |
| T7 Skenario S1–S6 | BELUM | | |
| T8 Pilih model terbaik | BELUM | | |
| T9 UI Streamlit | BELUM | | |
| T10 Analisis & angka | BELUM | | |
| T11 Laporan | BELUM | | |
| T12 Final & kumpul | BELUM | | |

### Checklist keputusan administratif

- [x] Metode 1D-CNN di data tabular: **dianggap disetujui, tidak perlu konfirmasi**
- [ ] Tanyakan ke dosen/asisten: target akurasi > 85% berlaku untuk **semua** skenario atau cukup minimal satu? (soal tidak menyebut; jawabannya menentukan strategi S3–S6)
- [ ] Cek tab C1–C8 di Sheets: tidak ada kombinasi metode yang kembar
- [ ] Tabel Sheets diperbaiki ("Imbalanced 1: SMOTE, Imbalanced 2: RUS", "bank-full.csv")
- [ ] Deadline diisi di README
- [ ] Repo GitHub dibuat, `requirements.txt` terkunci
