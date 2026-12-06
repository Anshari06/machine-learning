# LAPORAN TUGAS — Klasifikasi Label N dengan Neural Network

**Nama        :** (isi nama)
**NIM         :** (NIM)
**Kelas       :** (isi kelas)
**Mata Kuliah :** Machine Learning — Pertemuan 12: Deep Learning
**Dataset     :** `dataset/BlaBla.xlsx` (2.308 × 15)
**Metode      :** Klasifikasi Neural Network (Keras `Sequential`, TensorFlow 2.21)
**File program:** `tm-11-deeplearning/deep_learning.py`

---

## 1. Pendahuluan

Tugas ini melengkapi program 12 langkah pada modul Pertemuan 12: membangun model klasifikasi **Deep Learning** memakai TensorFlow/Keras, dari import library sampai confusion matrix dan laporan klasifikasi. Dataset `BlaBla.xlsx` sesuai modul secara literal: variabel input **Umur + B–M**, variabel output **N** (biner 0/1), sehingga aturan encoding Umur 1–5 dijalankan persis seperti tertera.

Untuk data manipulation dipakai **polars** (bukan pandas murni) — konsisten dengan tugas sebelumnya dan lebih hemat memori pada load Excel.

---

## 2. Deskripsi Dataset

**File:** `dataset/BlaBla.xlsx` — 2.308 baris × 15 kolom

| Kolom | Tipe | Peran |
|---|---|---|
| `A` | Int | Identifier (5 nilai unik) — **di-drop** |
| `UMUR_TAHUN` | Int | Fitur → di-encoding jadi **kategori 1–5** |
| `B` s/d `M` | Int biner 0/1 | Fitur (dipertahankan, termasuk `M` yang konstan = 1, sesuai modul "B sampai M") |
| `N` | Int | **Label output** — 0 atau 1 |

**Karakteristik data:**

- Label **timpang**: N=0 ada 1.629 (70.6%), N=1 ada 679 (29.4%)
- **1.221 baris duplikat persis** (dari 2.307 baris setelah validasi umur)
- 1 nilai kotor: `UMUR_TAHUN = 'Y'` (tidak bisa diparse sebagai angka)
- Missing values: 0

Kolom `A` di-drop karena hanya penanda baris (5 nilai). Catatan penting: deduplikasi hanya bermakna jika `A` sudah dibuang — baris yang isinya sama tapi beda nilai `A` tidak akan terdeteksi sebagai duplikat jika `A` masih ada. Duplikat dihapus sebelum split agar baris identik tidak muncul di train **dan** test sekaligus (data leakage).

---

## 3. Metodologi

| Langkah modul | Implementasi di `deep_learning.py` |
|---|---|
| 1. Import library | polars, pandas, numpy, seaborn, matplotlib, sklearn, Keras |
| 2. Load dataset | `pl.read_excel("dataset/BlaBla.xlsx")` |
| 3. Pisahkan fitur & label | Drop `A`; X = `UMUR_TAHUN`, B–M · y = `N` |
| 4. Encoding Umur | 1 = ≤20 · 2 = 21–30 · 3 = 31–40 · 4 = 41–50 · 5 = >50 |
| 5. Preprocessing | Buang 1 umur tidak valid → cek missing → deteksi outlier IQR (umur) → **hapus 1.221 duplikat** |
| 6. Split data | 80% latih / 20% uji, `random_state=42`, `stratify=y` |
| 7. Bangun model | `Sequential`: Dense(32, ReLU) → Dense(16, ReLU) → Dense(2, **Softmax**) |
| 8. Compile & train | `adam` + `sparse_categorical_crossentropy` · `StandardScaler` (fit hanya di train) · 100 epoch, batch 32, `validation_split=0.2` |
| 9. Evaluasi | `model.evaluate` di data uji |
| 10–11. Confusion matrix | `confusion_matrix` + heatmap seaborn |
| 12. Laporan klasifikasi | `classification_report` (precision/recall/F1) |

Alat: Python 3.10 · polars 1.43 · fastexcel (backend Excel polars) · scikit-learn 1.7 · TensorFlow 2.21 (CPU).

---

## 4. Source Code dan Hasil Eksekusi

Jalankan dari root project:

```
python tm-11-deeplearning/deep_learning.py
```

### Langkah 1 — Import library

```python
import polars as pl
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
```

`sys.stdout.reconfigure(encoding="utf-8")` ditambahkan agar output aman di konsol Windows (cp1252).

![Langkah 1](figures/terminal_tahap1.png)

### Langkah 2 — Load dataset

```python
df = pl.read_excel(DATASET_PATH)   # backend fastexcel
```

![Langkah 2](figures/terminal_tahap2.png)

Dataset terbaca 2.308 × 15. Label `N` terbaca sebagai string → langsung di-cast ke `Int64` karena hanya berisi "0"/"1".

### Langkah 3 — Pisahkan fitur dan label

```python
df = df.drop("A").with_columns(pl.col("N").cast(pl.Int64))
fitur_biner = list("BCDEFGHIJKLM")
```

![Langkah 3](figures/terminal_tahap3.png)

Distribusi kelas: **N=0 → 1.629 (70.6%)**, **N=1 → 679 (29.4%)**. Timpang ini yang menjadi alasan wajib `stratify` saat split di langkah 6.

### Langkah 4 — Encoding Umur (aturan 1–5 modul)

```python
df = df.with_columns(
    pl.when(pl.col("UMUR_TAHUN") <= 20).then(1)
    .when(pl.col("UMUR_TAHUN") <= 30).then(2)
    .when(pl.col("UMUR_TAHUN") <= 40).then(3)
    .when(pl.col("UMUR_TAHUN") <= 50).then(4)
    .when(pl.col("UMUR_TAHUN") >  50).then(5)
    .otherwise(None)
    .alias("UMUR_KATEGORI")
)
```

![Langkah 4](figures/terminal_tahap4.png)

Hasil: kategori 1 → 785 · 2 → 566 · 3 → 451 · 4 → 294 · 5 → 211. Semua bin terisi, dan **1 data umur tidak valid** otomatis menjadi `null` (nilainya `'Y'`).

![Distribusi umur hasil encoding](figures/02_distribusi_umur.png)

### Langkah 5 — Preprocessing (missing value, outlier, duplikat)

```python
df = df.drop_nulls(subset=["UMUR_KATEGORI"])          # buang 1 baris 'Y'
n = df.height
df = df.unique(maintain_order=True)                   # hapus duplikat
# outlier umur dicek lewat IQR, hanya dideteksi
```

![Langkah 5](figures/terminal_tahap5.png)

- Umur tidak valid: **1 baris** dihapus (2.308 → 2.307), missing value kini 0
- Outlier umur via IQR: batas [−16, 72] → **6 outlier** — umur tetap dipertahankan karena nilainya lega secara domain
- Duplikat persis: **1.221 baris dihapus** (2.307 → **1.086 data bersih**)
- Fitur biner 0/1 dan kategori umur bersifat diskrit — pemisahan outlier IQR tidak relevan untuk mereka

### Langkah 6 — Split data 80/20

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

![Langkah 6](figures/terminal_tahap6.png)

Data akhir 1.086 baris → **868 latih / 218 uji**. Proporsi kelas tetap dengan `stratify`: uji = {N=0: 99, N=1: 119}.

![Distribusi label N](figures/01_distribusi_kelas.png)

### Langkah 7 — Bangun model klasifikasi

```python
model = Sequential([
    Dense(32, activation="relu", input_shape=(13,)),
    Dense(16, activation="relu"),
    Dense(2,  activation="softmax"),
])
```

![Langkah 7](figures/terminal_tahap7.png)

Total **1.010 parameter** (448 + 528 + 34). Dua layer hidden `relu` menangkap kombinasi non-linear antara umur dan 12 fitur biner; output 2 unit `softmax` untuk klasifikasi 2 kelas.

### Langkah 8 — Compile & train

```python
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit hanya di train
X_test_s  = scaler.transform(X_test)
history = model.fit(X_train_s, y_train, epochs=100,
                    batch_size=32, validation_split=0.2, verbose=2)
```

![Langkah 8](figures/terminal_tahap8.png)

*(log 100 epoch diringkas: tampak 2 epoch awal dan epoch terakhir)*

![Kurva training](figures/03_training_history.png)

Akurasi naik dari 52,2% (epoch 1) → 94,96% pada epoch 100. Validation accuracy stabil di kisaran 88–90% sejak epoch ~5.

### Langkah 9 — Evaluasi

```python
loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
```

![Langkah 9](figures/terminal_tahap9.png)

Test loss 0.3289, test accuracy **92,20%** vs train 94,96% — selisih 2,75%, model tidak overfit dalam kondisi bermakna.

### Langkah 10–11 — Confusion matrix

```python
y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred)
```

![Langkah 10-11](figures/terminal_tahap10.png)

![Heatmap confusion matrix](figures/04_confusion_matrix.png)

Di 218 data uji: 90 N=0 benar + 111 N=1 benar = **201 benar (92,2%)**.

### Langkah 12 — Laporan klasifikasi

```python
print(classification_report(y_test, y_pred, target_names=["N=0", "N=1"], digits=4))
```

![Langkah 12](figures/terminal_tahap11.png)

---

## 5. Hasil dan Pembahasan

### 5.1 Metrik utama (218 data uji)

| Metrik | Nilai | Makna |
|---|---|---|
| **Accuracy** | **92,20%** | 201 dari 218 sampel terklasifikasi benar |
| Loss (testing) | 0.3289 | Konsisten dengan akurasi tinggi |
| Macro F1 | 0.9213 | Kedua kelas seimbang performanya |
| Selisih train–test | 2,75 poin | Tidak ada overfitting berarti |

Tanpa model: menebak kelas mayoritas pada data uji (N=1, 119/218) hanya menghasilkan **54,6%**. Lonjakan ~37,6 poin ke 92,2% menunjukkan model mempelajari pola fitur, bukan sekadar menebak kelas dominan.

### 5.2 Confusion matrix

| | Prediksi N=0 | Prediksi N=1 |
|---|---|---|
| **Aktual N=0** | 90 (TN) | 9 (FP) |
| **Aktual N=1** | 8 (FN) | 111 (TP) |

- Recall N=1 = **0.9328**: dari 119 sampel N=1, hanya 8 yang luput
- Recall N=0 = **0.9091**: dari 99 sampel N=0, hanya 9 yang salah
- False positive (9) dan false negative (8) hampir setara → kesalahan model tidak condong ke kelas tertentu

### 5.3 Kurva training

Validation accuracy capai ~89% cukup cepat (epoch < 10) lalu platô, sementara validation loss perlahan naik setelah epoch ~40 (0.30 → 0.34). Ini tanda khas **mild overfitting pada stadium akhir** — akurasi test tetap tinggi (92,2%), namun training sebenarnya bisa dipangkas lebih pendek.

### 5.4 Kelebihan & keterbatasan

**Kelebihan:** akurasi tinggi di kedua kelas meskipun data timpang; pipeline preprocessing bersih (duplikat dihapus sebelum split → tanpa data leakage); alur reproducible (`set_seed` + `random_state=42`).

**Keterbatasan:** kolom `M` konstan (tanpa informasi); hanya 1.086 baris unik untuk 13 fitur; data biner tanpa dokumentasi asalnya sehingga makna fitur tidak bisa diinterpretasikan secara domain.

---

## 6. Kesimpulan

1. Seluruh 12 langkah modul berhasil dijalankan pada `BlaBla.xlsx`: encoding Umur **persis** aturan modul (1=≤20 … 5=>50), split 80/20, model `Sequential` 3 layer, compile & train 100 epoch.
2. Preprocessing menghasilkan dataset 1.086 baris bersih: 1 umur tidak valid dibuang, **1.221 duplikat dihapus** (anti data leakage), outlier dideteksi via IQR.
3. Model bertambah 1.010 parameter mendapat **accuracy 92,20%** dengan macro F1 **0.9213** — jauh di atas baseline 54,6%.
4. Confusion matrix seimbang antarkelas (FP 9, FN 8) dan rentang antar train-test hanya 2,75 poin → model general dengan baik.
5. **Saran pengembangan:** gunakan `EarlyStopping` (validation loss mulai naik setelah epoch ~40), atau `class_weight` untuk mengoreksi ketimpangan 70/30, dan kurangi epoch jika memakai dataset ini kembali.

---

## Lampiran

- Program: `tm-11-deeplearning/deep_learning.py` (run: `python tm-11-deeplearning/deep_learning.py`)
- Grafik: `tm-11-deeplearning/figures/01–04_*.png`
- Screenshot terminal per langkah: `figures/terminal_tahap1.png–terminal_tahap11.png`
- Pembuat screenshot: `python tm-11-deeplearning/make_terminal_screenshots.py` (menjalankan program lalu hasilkan PNG dari output aslinya; log epoch di langkah 8 dilipat dengan penanda)
- Dependensi: Python 3.10, polars 1.43, fastexcel, scikit-learn 1.7, seaborn/matplotlib, TensorFlow 2.21 (`pip install tensorflow polars fastexcel`)
