# Panduan Pengerjaan — Tugas Clustering K-Modes (Modul 13)

> Kelompok **Ganjil** → K-Modes. Dataset: `StudentPerformanceFactors.csv` (6.607 baris, 20 kolom).

## Isi folder

```
Tugas_Clustering_KModes/
├── StudentPerformanceFactors.csv   # data asli (wajib dikumpulkan)
├── clustering_kmodes.py            # program python (wajib dikumpulkan)
├── panduan.md                      # file ini
└── hasil/                          # screenshot otomatis + output (untuk laporan)
```

Nama file ZIP: **`Tugas Clustering_Kelompok XXX.Zip`** (ganti XXX dengan nomor kelompok).
Deadline: **Senin, 24 November 2025, 23.59 WIB**.

---

## Step 1 — Persiapan

```bash
pip install kmodes pandas numpy matplotlib seaborn scikit-learn scipy
python clustering_kmodes.py
```
Pastikan CSV berada satu folder dengan script. Semua gambar tersimpan di `hasil/`.
Catatan: kalau pakai Jupyter/VSCode dan ingin grafik muncul langsung, hapus baris `matplotlib.use("Agg")`.

## Step 2 — Kenapa K-Modes & fitur apa yang dipakai

- K-Means memakai jarak Euclidean → hanya cocok untuk data **numerik**.
- K-Modes memakai **modus** sebagai centroid dan **dissimilarity (jumlah atribut yang berbeda)** sebagai jarak → cocok untuk data **kategorikal**.
- Maka yang dipakai hanya **13 kolom kategorikal** (Parental_Involvement, Access_to_Resources, Extracurricular_Activities, Motivation_Level, Internet_Access, Family_Income, Teacher_Quality, School_Type, Peer_Influence, Learning_Disabilities, Parental_Education_Level, Distance_from_Home, Gender).
- Kolom numerik (Hours_Studied, Attendance, dst.) tidak ikut clustering, tapi dipakai di akhir untuk **menginterpretasi** cluster.

## Step 3 — Pemetaan ke langkah di modul

| No modul | Isi | Di script | Gambar/hasil |
|---|---|---|---|
| 1–3 | import tools, data, `shape` | bagian `[2]`,`[3]` | screenshot terminal |
| 4 | statistik deskriptif | `df.describe()` | screenshot terminal |
| 5 | cek null | `df.isnull().sum()` | 3 kolom null: Teacher_Quality (78), Parental_Education_Level (90), Distance_from_Home (67) |
| 6 | cek outlier | IQR + boxplot | `01_boxplot_outlier.png` |
| 7 | visual tiap fitur | countplot (pengganti histplot karena data kategorikal) | `02_countplot_fitur.png` |
| 8 | relasi antar fitur | heatmap Cramér's V (pengganti regplot) | `03_heatmap_asosiasi.png` |
| 9 | sebaran per Gender | countplot Motivation_Level per Gender | `04_motivation_vs_gender.png` |
| 10 | Elbow | `KModes.cost_` untuk k=1..10 | `05_elbow_kmodes.png` |
| 11 | bangun model | `KModes(n_clusters=K, init="Huang")` | centroid = modus tiap cluster |
| 12–13 | visual cluster | proyeksi PCA ke 2D + centroid | `06_visual_cluster.png`, `07_profil_cluster.png` |
| 14 | Silhouette | `silhouette_score(..., metric="hamming")` | screenshot terminal |

Bagian "`#tambahkan code disini`" di modul sudah diisi (describe, isnull, outlier, `plt.show()`/simpan gambar).

## Step 4 — Penanganan missing value
Tiga kolom kategorikal punya null → diisi **modus** kolomnya (`fillna(mode)`), karena rata-rata tidak berlaku untuk kategori. Alasan lain tidak dihapus: jumlahnya kecil (<1,4%) tapi menghapus tetap membuang data.

## Step 5 — Menentukan K (Elbow)
Hasil run (cost makin kecil seiring k naik):

| k | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| cost | 34.912 | 31.006 | 29.859 | 28.510 | 27.355 | 26.942 |

Penurunan terbesar terjadi dari k=1→2, lalu melandai; kurva tidak punya "siku" yang tajam. Script memakai **K = 3** (kompromi: sudah melewati penurunan terbesar, dan masih mudah diinterpretasi).
**Cek ulang grafik `05_elbow_kmodes.png` kelompok kalian** — kalau menurut kalian siku ada di angka lain, ubah `K = 3` di bagian `[11]`. Silhouette tertinggi sebenarnya di k=2 (0,0899), bisa disebut sebagai pembanding di laporan.

## Step 6 — Hasil model (K=3)

| Cluster | Anggota | Ciri modus utama |
|---|---|---|
| 0 | 2.723 | Access_to_Resources High, Parental_Involvement Medium, Family_Income Medium, Public, Female |
| 1 | 1.380 | Parental_Involvement High, **Private**, Family_Income Medium, Female |
| 2 | 2.504 | Family_Income **Low**, Peer_Influence Neutral, Public, Male |

Rata-rata Exam_Score: cluster 0 = 67,44 · cluster 1 = 67,66 · cluster 2 = 66,78.
Silhouette (Hamming) = **0,0748**; total cost = **29.859**.

## Step 7 — Cara menulis penjelasan di laporan

1. **Pendahuluan**: apa itu clustering, K-Means vs K-Modes, kenapa K-Modes untuk data kategorikal.
2. **Dataset**: sumber, jumlah baris/kolom, fitur kategorikal yang dipakai.
3. **Preprocessing**: screenshot null + outlier, jelaskan imputasi modus. Outlier hanya ada di kolom numerik (tidak dipakai di K-Modes).
4. **EDA**: screenshot gambar 02, 03, 04 dan 1–2 kalimat interpretasi tiap gambar.
5. **Penentuan K**: gambar 05 + alasan memilih K.
6. **Hasil clustering**: tabel centroid, jumlah anggota, gambar 06 dan 07.
7. **Evaluasi**: Silhouette Score + interpretasi.
8. **Kesimpulan**.

## Step 8 — Catatan jujur untuk interpretasi (penting biar tidak salah klaim)

- Silhouette 0,07 itu **rendah** (mendekati 0 → cluster saling tumpang tindih / struktur cluster lemah). Tulis apa adanya; jangan disebut "cluster sangat baik".
- Di gambar 06, titik antar cluster tampak bercampur karena PCA pada data one-hot hanya menangkap ~15% variansi dan lebih dipengaruhi variabel biner (Gender, School_Type). Ini keterbatasan visualisasi 2D, bukan error kode.
- Perbedaan Exam_Score antar cluster kecil (selisih <1 poin), jadi jangan menyimpulkan cluster tertentu "lebih pintar". Yang bisa disimpulkan: cluster lebih mencerminkan **latar belakang** (tipe sekolah, pendapatan, keterlibatan orang tua) daripada hasil ujian.
- Karena jarak K-Modes hanya menghitung kecocokan kategori, centroid tiap cluster banyak yang sama (Motivation Medium, Internet Yes, dll.) — itu wajar karena itu modus global data.

## Step 9 — Checklist pengumpulan

- [ ] Screenshot terminal (shape, describe, null, outlier, elbow cost, centroid, silhouette) — isi `hasil/output_terminal.txt`
- [ ] Screenshot 7 gambar di `hasil/`
- [ ] Laporan (PDF/Word) berisi screenshot + penjelasan
- [ ] `clustering_kmodes.py`
- [ ] `StudentPerformanceFactors.csv`
- [ ] Zip dengan nama `Tugas Clustering_Kelompok XXX.Zip`

> ⚠️ Aturan modul: data satu kelas harus sama, antar kelas tidak boleh sama. Pastikan dataset ini sudah disepakati/tidak bentrok dengan kelas lain sebelum dikumpulkan.
