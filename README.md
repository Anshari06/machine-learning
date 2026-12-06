# Praktikum Machine Learning

Kumpulan tugas praktikum mata kuliah Machine Learning — Semester 5, Fakultas Vokasi Universitas Airlangga.

Di repo ini aku nyatet perjalanan belajar ML dari bawah: mulai dari rapihin data berantakan, normalisasi, sampai nyeleksi fitur mana yang beneran ngaruh ke target. Semua diimplementasi pakai Python.

## Daftar Tugas

| Folder / File | Topik | Isi |
|---|---|---|
| `tm-2-preprocessing/` | Data Preprocessing | Cek & handling missing value, deteksi outlier IQR pada dataset salary & wine |
| `tm-3-normalisasi/` | Data Transformation | Normalisasi (Simple Feature Scaling, Min-Max, Z-Score) pada dataset wine, salary, dan Spotify |
| `tm-4-seleksi/` | Seleksi Fitur | Chi-Square untuk fitur kategorikal & ANOVA untuk fitur numerikal terhadap target Salary |
| `tm-5-ekstraksi/` | Ekstraksi Fitur | PCA dengan n komponen bebas dan n komponen optimal pada dataset salary |
| `tm-6-imbalanced/` | Imbalanced Data | SMOTE, SMOTE-ENN, ROS, dan RUS pada dataset WineQT + visualisasi sebelum/sesudah |
| `tm-9-Tugas_Clustering_KModes/` | Clustering | K-Modes pada StudentPerformanceFactors: elbow, visual cluster, profil tiap cluster |
| `kmodes/` | Clustering | Script K-Modes terpisah pada dataset car_evaluation |
| `tm-10-Regresi/` | Regresi | Analisis regresi lengkap: EDA, heatmap korelasi, feature importance, prediksi vs aktual |
| `tm-11-deeplearning/` | Deep Learning | Training model deep learning + kurva training & confusion matrix |
| `tm-12-cnn-brain-tumor/` | CNN | Klasifikasi tumor otak 4 kelas pakai CNN (DenseNet), figures & laporan |
| `ml-proyek-1/` | Proyek | Cleaning dataset Strava Running Data buat running predicted |
| `dataset/spotify-data-visualization.ipynb` | Data Visualization | Eksplorasi & visualisasi data lagu Spotify |
| `Tugas UAS/` | UAS | (belum ada isi) |

## Dataset

- `Salary_Data.csv` — gaji karyawan (Age, Gender, Education Level, Job Title, Years of Experience, Salary)
- `WineQT.csv` — kualitas wine dari 11 fitur kimiawi
- `songs_normalize.csv` — lagu-lagu hit Spotify 2000–2019
- `car_evaluation.csv` — evaluasi mobil (acceptability) buat K-Modes
- `StudentPerformanceFactors.csv` — faktor performa siswa (di dalam folder tm-9)
- `foods.csv`, `healthy_eating_dataset.csv`, `BlaBla.xlsx` — dataset tambahan

## Tools

- Python (polars untuk manipulasi data, scipy untuk uji statistik, scikit-learn & TensorFlow/Keras untuk model)
- Jupyter Notebook

## Penjelasan Tiap TM

TM (Tatap Muka) adalah pertemuan ke-N praktikum, dan tiap folder `tm-N` berisi pengerjaan tugas dari pertemuan tersebut.

### tm-2-preprocessing — Data Preprocessing
**Materinya:** sebelum data bisa diapapun, dia harus bersih dulu. Dua musuh utamanya: *missing value* (data kosong) dan *outlier* (nilai ekstrem).

**Yang dikerjakan:**
- `datasalary.py` — cek missing value per kolom, lalu ditangani sesuai karakternya: baris dengan target kosong di-drop, kolom kategorikal diisi modus, kolom numerik diisi median (lebih tahan banting terhadap outlier daripada mean)
- `datawine.py` — dataset wine yang sudah bersih dari missing value, lalu dideteksi outliernya pakai metode IQR dan ditangani dengan capping (nilai di luar batas dipotong ke batas terdekat, jadi nggak ada baris yang dibuang)

### tm-3-normalisasi — Data Transformation
**Materinya:** kolom-kolom numerik sering punya skala yang beda jauh (umur 20–60 vs gaji 35.000–250.000). Normalisasi menyamakan skalanya tanpa merusak informasi, biar adil buat algoritma ML di tahap selanjutnya.

**Yang dikerjakan:** tiga metode normalisasi diuji pada tiga dataset (`wine.py`, `salary.py`, `spotify.py`):
- *Simple Feature Scaling* — semua nilai dibagi nilai maksimum kolomnya
- *Min-Max* — dipetakan ke rentang [0, 1]
- *Z-Score* — diubah jadi distribusi dengan rata-rata 0 dan standar deviasi 1

### tm-4-seleksi — Seleksi Fitur
**Materinya:** nggak semua kolom di dataset beneran punya hubungan dengan target. Seleksi fitur bertanya: "fitur mana yang beneran ngaruh?" — dengan bukti statistik, bukan kira-kira.

**Yang dikerjakan:** `salary.py` menyeleksi 5 fitur terhadap target `Salary`:
- Fitur kategorikal (Gender, Education Level, Job Title) diuji pakai **Chi-Square** — target Salary numerik dikelompokkan dulu jadi Low/Medium/High sesuai aturan "numerik harus dikelompokkan kalau mau Chi-Square"
- Fitur numerikal (Age, Years of Experience) diuji pakai **ANOVA** — dibagi 4 kuartil, lalu diuji apakah rata-rata Salary beda signifikan antar kuartil (t-test nggak kepake karena cuma sanggup bandingin 2 kelompok)
- Hasilnya: kelima fitur signifikan (p < 0,05) dan layak dipertahankan

### tm-5-ekstraksi — Ekstraksi Fitur
**Materinya:** kalau seleksi fitur milih fitur yang udah ada, ekstraksi fitur bikin fitur baru yang lebih ringkas dari yang lama.

**Yang dikerjakan:** PCA pada dataset salary — dua versi: n komponen bebas (`salary.py`) dan n komponen optimal (`salary_optimal.py`), hasil transformasinya disimpan ke CSV.

### tm-6-imbalanced — Imbalanced Data
**Materinya:** kalau kelas mayoritas jauh lebih banyak dari kelas minoritas, model bakal pilih gampang: prediksi kelas mayoritas terus. Resampling menyeimbangkan data sebelum training.

**Yang dikerjakan:** `wine.py` ngebandingin 4 metode pada WineQT — **SMOTE** (sintesis data minoritas), **SMOTE-ENN** (SMOTE + bersihin borderline pakai ENN), **ROS** (random oversampling), dan **RUS** (random undersampling) — plus plot distribusi kelas sebelum/sesudah (`before.png`, `smote_after.png`, dst).

### tm-9 — Clustering K-Modes
**Materinya:** K-Modes itu K-Means versi data kategorikal — jaraknya diukur dari jumlah atribut yang beda, bukan jarak euclidean.

**Yang dikerjakan:** `clustering_kmodes.py` pada StudentPerformanceFactors: deteksi outlier, visualisasi distribusi, cari jumlah cluster optimal via elbow, lalu profil tiap cluster. Script terpisah `kmodes/car_evaluation_kmodes.py` ngejalanin K-Modes di car_evaluation.

### tm-10 — Regresi
**Yang dikerjakan:** `regresi.py` — analisis regresi lengkap dari EDA (histogram target, heatmap korelasi, scatter, boxplot) sampai model: feature importance dan plot prediksi vs aktual. Hasilnya di `figures/`.

### tm-11 — Deep Learning
**Yang dikerjakan:** `deep_learning.py` — training model deep learning dengan monitoring kurva training, distribusi kelas & fitur, dan evaluasi lewat confusion matrix.

### tm-12 — CNN Brain Tumor
**Yang dikerjakan:** `cnn_brain_tumor.ipynb` / `.py` — klasifikasi gambar MRI tumor otak 4 kelas (glioma, meningioma, notumor, pituitary) pakai CNN berbasis DenseNet. Output: kurva training, confusion matrix, dan contoh prediksi salah.

## Catatan

- File laporan (.pdf/.docx) dan arsip pengumpulan tugas (.zip) sengaja tidak di-track di repo ini (lihat `.gitignore`)
- `dataset/archive/` (dataset MRI brain tumor, ~320 MB dari [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)) dan model `.keras` juga di-ignore — unduh ulang dari Kaggle kalau mau jalanin tm-12
- README ini ditulis dengan bantuan [Claude](https://claude.com/claude-code)
