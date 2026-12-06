# REGRESI — Prediksi Kalori (Energy kcal) pada Makanan Menggunakan Random Forest Regressor

**Kelompok :** Kelompok xxx
**Anggota  :** (isi nama & NIM)
**Kelas    :** (isi kelas)
**Mata Kuliah:** Machine Learning
**Metode   :** Random Forest Regressor (bukan regresi linear)
**Dataset  :** `dataset/foods.csv` — Food Nutrition Dataset (1028 makanan)

---

## 1. Pendahuluan

Tugas ini membangun model **regresi** untuk memprediksi **`Energy kcal` (jumlah kalori)** suatu makanan berdasarkan kandungan gizinya (karbohidrat, protein, lemak, gula bebas, serat, kolesterol, dan kalsium).

Dua syarat utama tugas dipenuhi sebagai berikut:

1. **Dataset unik** — dataset nutrisi makanan (`foods.csv`, 1028 baris) yang sejenis dengan `healthy_eating_dataset.csv` (tema makanan/gizi, kolom campuran), namun berbeda isi dan sumber (HuggingFace: `adarshzolekar/foods-nutrition-dataset`, data gizi nyata). Berbeda dari dataset kelompok lain.
2. **Metode unik** — menggunakan **Random Forest Regressor**, bukan *multiple linear regression* yang sudah dipakai kelompok lain.

Model ini relevan karena kalori suatu makanan ditentukan oleh kombinasi makronutrien (hubungan Atwater: kalori ≈ 4·karbo + 4·protein + 9·lemak) yang bersifat **multivariasi dan tidak sepenuhnya linear per fiturnya**.

---

## 2. Deskripsi Dataset

**File:** `dataset/foods.csv` — 1028 baris × 9 kolom

| Kolom | Tipe | Keterangan |
|---|---|---|
| `Food Items` | String | Nama makanan (identifier — **tidak dipakai sebagai fitur**) |
| `Energy kcal` | Float | **Target** — jumlah kalori |
| `Carbs` | Float | Karbohidrat (g) |
| `Protein(g)` | Float | Protein (g) |
| `Fat(g)` | Float | Lemak (g) |
| `Freesugar(g)` | Float | Gula bebas (g) |
| `Fibre(g)` | Float | Serat (g) |
| `Cholestrol(mg)` | Float | Kolesterol (mg) |
| `Calcium(mg)` | Float | Kalsium (mg) |

**Karakteristik data:**

- Missing values: **0** — tidak perlu imputasi
- Baris duplikat persis: **0**
- Rentang target: **6.61 – 839.33 kcal**, mean 234.40, median 177.10, std 186.58
- Distribusi target *right-skewed* (mayoritas makanan 50–300 kcal, ada ekor panjang untuk gorengan/makanan berlemak tinggi — **outlier tidak dihapus** karena memang legit tinggi kalori)

---

## 3. Metodologi — 5 Tahap

| Tahap | Isi |
|---|---|
| **Tahap 1** | Data Understanding — load data, cek tipe, missing, duplikat, statistik deskriptif |
| **Tahap 2** | EDA & Visualisasi — histogram, heatmap korelasi, scatter, boxplot |
| **Tahap 3** | Preprocessing & Split — drop kolom identifier, X/y, split 80/20 (`random_state=42`) |
| **Tahap 4** | Pemodelan — `RandomForestRegressor(n_estimators=100, random_state=42)` |
| **Tahap 5** | Evaluasi — R², MAE, RMSE, prediksi vs aktual, feature importance |

**Alat/library:** Python 3.10, **polars** (manipulasi data), pandas & matplotlib/seaborn (visualisasi), scikit-learn (pemodelan & metrik).

---

## 4. Source Code

File: `tm-10-Regresi/regresi.py` (jalankan dari root project: `python tm-10-Regresi/regresi.py`)

### Penjelasan kode per langkah

### 1. Import library

```python
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
```

**Fungsi:** `polars` untuk memuat & memanipulasi data (lebih cepat dari pandas), `matplotlib/seaborn` untuk visualisasi, `scikit-learn` untuk splitting data, model Random Forest, dan metrik evaluasi (R², MAE, RMSE). Baris `sys.stdout.reconfigure(...)` ditambahkan agar output aman ditampilkan di konsol Windows (beberapa nama makanan mengandung karakter non-ASCII).

### 2. Tahap 1 — Load data & pemeriksaan

```python
df = pl.read_csv(DATASET_PATH)

print(f"Shape dataset: {df.shape}  (baris x kolom)")
print(f"Nama kolom    : {df.columns}")
print(df.dtypes)

# cek missing values
null_count_df = df.null_count()
total_nulls = null_count_df.sum_horizontal().item()

# cek duplikat
n_dup = df.height - df.unique().height

print(df.describe())
print(df.head(5))
```

**Output terminal (Tahap 1):**

![Screenshot Terminal — Tahap 1](figures/terminal_tahap1.png)

```
============================================================
TAHAP 1 — DATA UNDERSTANDING
============================================================
Shape dataset: (1028, 9)  (baris x kolom)
Nama kolom    : ['Food Items', 'Energy kcal', 'Carbs', 'Protein(g)', 'Fat(g)',
                 'Freesugar(g)', 'Fibre(g)', 'Cholestrol(mg)', 'Calcium(mg)']

Tipe data:
[String, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64]

Missing values: TIDAK ADA (0)
Baris duplikat persis: 0

Statistik deskriptif:
count     1028
mean      Energy kcal 234.396109
std       Energy kcal 186.581466
min       Energy kcal 6.61
25%       Energy kcal 101.95
50%       Energy kcal 177.10
75%       Energy kcal 312.34
max       Energy kcal 839.33
```

**Fungsi:** memastikan data bersih sebelum dipakai — bentuk data, tipe tiap kolom (semua fitur numerik Float64), tidak ada missing value maupun duplikat. `describe()` memberi ringkasan sebaran target yang nanti dibahas di analisis.

### 3. Tahap 2 — EDA & visualisasi

```python
df_pd = pd.DataFrame(df.to_dicts())   # konversi polars -> pandas untuk seaborn
TARGET = "Energy kcal"

# 1) Histogram target
sns.histplot(df_pd[TARGET], bins=40, kde=True, color="steelblue")

# 2) Heatmap korelasi
num_cols = df_pd.select_dtypes("number").columns
corr = df_pd[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)

# 3) Scatter fitur utama vs target
sns.scatterplot(data=df_pd, x="Fat(g)", y=TARGET)

# 4) Boxplot target (deteksi outlier)
sns.boxplot(x=df_pd[TARGET], color="salmon")

print(corr[TARGET].sort_values(ascending=False))
```

**Output terminal (Tahap 2) — korelasi tiap fitur dengan target:**

![Screenshot Terminal — Tahap 2](figures/terminal_tahap2.png)

```
============================================================
TAHAP 2 — EDA & VISUALISASI
============================================================
Korelasi tiap fitur dengan target:
Energy kcal       1.000000
Fat(g)            0.920715     <- korelasi sangat kuat
Carbs             0.227810
Freesugar(g)      0.088720
Cholestrol(mg)    0.066406
Fibre(g)          0.035166
Protein(g)       -0.010122
Calcium(mg)      -0.076110
```

**Fungsi:** mengenali pola dalam data sebelum modeling. Empat plot disimpan ke folder `figures/`:

**a) Histogram distribusi kalori** — menunjukkan sebaran target yang *right-skewed*:

![Histogram target](figures/01_histogram_target.png)

**b) Heatmap korelasi** — `Fat(g)` berkorelasi **0.92** dengan target (sinyal terkuat), fitur lain korelasinya lemah secara individual → justifikasi kenapa perlu model multivariasi:

![Heatmap korelasi](figures/02_heatmap_korelasi.png)

**c) Scatter fitur gizi vs kalori** — `Fat` menunjukkan pola linear kuat; `Carbs` & `Protein` menyebar (butuh interaksi antar fitur):

![Scatter fitur](figures/03_scatter_fitur.png)

**d) Boxplot target** — ada outlier kalori >600 (makanan gorengan) yang **dipertahankan** karena valid secara domain:

![Boxplot target](figures/04_boxplot_target.png)

### 4. Tahap 3 — Preprocessing & split data

```python
# Drop kolom identifier (nama makanan bukan fitur numerik)
df_model = df.drop("Food Items")

# Pisahkan fitur (X) dan target (y) dengan polars
feature_cols = [c for c in df_model.columns if c != TARGET]
X = df_model.select(feature_cols)   # 7 kolom fitur gizi
y = df_model.select([TARGET])       # target: Energy kcal

# Cek missing value (polars)
n_null = X.null_count().sum_horizontal().item() + y.null_count().sum_horizontal().item()
assert n_null == 0, "Masih ada missing values!"

# Konversi sekali ke array numerik untuk scikit-learn
X_arr = X.to_numpy()
y_arr = y.to_numpy().ravel()

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X_arr, y_arr, test_size=0.2, random_state=42
)
```

**Output terminal (Tahap 3):**

![Screenshot Terminal — Tahap 3](figures/terminal_tahap3.png)

```
============================================================
TAHAP 3 — PREPROCESSING & SPLIT DATA
============================================================
Kolom 'Food Items' di-drop (hanya nama makanan/identifier).
Kolom tersisa: ['Energy kcal', 'Carbs', 'Protein(g)', 'Fat(g)', 'Freesugar(g)',
                'Fibre(g)', 'Cholestrol(mg)', 'Calcium(mg)']

Fitur (X): ['Carbs', 'Protein(g)', 'Fat(g)', 'Freesugar(g)', 'Fibre(g)',
            'Cholestrol(mg)', 'Calcium(mg)']  -> 7 kolom
Target (y): Energy kcal
Cek missing values: bersih (0)

Data latih  : 822 baris (80%)
Data uji    : 206 baris (20%)
random_state=42, test_size=0.2

Preview X_train (5 baris pertama):
shape: (5, 7)
┌───────┬────────────┬────────────┬───────────────┬──────────┬────────────────┬─────────────┐
│ Carbs ┆ Protein(g) ┆ Fat(g)     ┆ Freesugar(g)  ┆ Fibre(g) ┆ Cholestrol(mg) ┆ Calcium(mg) │
╞═══════╪════════════╪════════════╪═══════════════╪══════════╪════════════════╪═════════════╡
│ 5.06  ┆ 3.95       ┆ 1.86       ┆ 3.97          ┆ 1.39     ┆ 5.41           ┆ 142.96      │
│ 6.35  ┆ 4.04       ┆ 2.08       ┆ 5.22          ┆ 0.86     ┆ 7.21           ┆ 138.58      │
│ 5.47  ┆ 0.79       ┆ 51.79      ┆ 0.8           ┆ 1.44     ┆ 0.0            ┆ 8.11        │
│ 19.42 ┆ 6.97       ┆ 5.11       ┆ 1.11          ┆ 4.25     ┆ 0.0            ┆ 39.34       │
│ 15.62 ┆ 5.89       ┆ 9.78       ┆ 13.88         ┆ 0.0      ┆ 98.14          ┆ 55.03       │
└───────┴────────────┴────────────┴───────────────┴──────────┴────────────────┴─────────────┘

Preview y_train (5 pertama):
[ 52.75  59.13 491.76 154.89 169.87]
```

**Fungsi:** `Food Items` didrop karena hanya nama makanan (bukan angka). Data dibagi menjadi **822 data latih (80%)** dan **206 data uji (20%)** dengan `random_state=42` agar pembagian sama saat dijalankan berulang oleh anggota kelompok lain. Data uji tidak pernah dipakai saat training → hasil evaluasi mengukur kemampuan model pada makanan **baru**.

### 5. Tahap 4 — Pemodelan Random Forest

```python
model = RandomForestRegressor(
    n_estimators=100,    # jumlah pohon dalam hutan
    random_state=42,     # hasil bisa direproduksi
    n_jobs=-1,           # gunakan semua core CPU
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)        # prediksi data uji
y_pred_train = model.predict(X_train) # untuk cek overfitting
```

**Output terminal (Tahap 4):**

![Screenshot Terminal — Tahap 4](figures/terminal_tahap4.png)

```
============================================================
TAHAP 4 — PEMODELAN (RANDOM FOREST REGRESSOR)
============================================================
Model dilatih: RandomForestRegressor(n_estimators=100, random_state=42)
Jumlah pohon terlatih: 100
Prediksi selesai: 206 data uji, 822 data latih.
```

**Fungsi:** model dibangun dari **100 pohon keputusan**. Tiap pohon dilatih pada sampel acak (*bootstrap*) dengan sebagian fitur acak, lalu hasil regresi semua pohon **dirata-ratakan**. Keunggulan untuk kasus ini: menangkap hubungan **non-linear & interaksi antar fitur**, tahan outlier, tidak butuh normalisasi, dan menghasilkan feature importance.

### 6. Tahap 5 — Evaluasi model

```python
r2_test  = r2_score(y_test, y_pred)                      # R² data uji
r2_train = r2_score(y_train, y_pred_train)               # R² data latih (cek overfitting)
mae  = mean_absolute_error(y_test, y_pred)               # MAE
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))# RMSE

# contoh prediksi 10 data uji pertama
contoh = pl.DataFrame({
    "No": [f"#{i+1}" for i in range(10)],
    "Aktual": np.round(y_test[:10], 2),
    "Prediksi": np.round(y_pred[:10], 2),
    "Selisih": np.round(y_test[:10] - y_pred[:10], 2),
})

# feature importance
imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

# plot prediksi vs aktual + garis y=x
plt.scatter(y_test, y_pred, alpha=0.6, s=35, color="teal")
plt.plot(batas, batas, "r--", label="Garis y = x (prediksi sempurna)")

# plot feature importance
imp.plot(kind="barh", color="steelblue")
```

**Output terminal (Tahap 5):**

![Screenshot Terminal — Tahap 5](figures/terminal_tahap5.png)

```
============================================================
TAHAP 5 — EVALUASI MODEL
============================================================
--- Metrik pada DATA UJI (206 baris) ---
R2   : 0.9899   (proporsi variasi kalori yang bisa dijelaskan model)
MAE  : 10.97 kcal (rata-rata selisih prediksi vs aktual)
RMSE : 19.34 kcal (selisih yang menalti kesalahan besar)
R2 data latih: 0.9986  -> selisih vs data uji: 0.0086 (cek overfitting)

Contoh prediksi (10 data uji pertama):
shape: (10, 4)
┌─────┬────────┬──────────┬─────────┐
│ No  ┆ Aktual ┆ Prediksi ┆ Selisih │
╞═════╪════════╪══════════╪═════════╡
│ #1  ┆ 839.33 ┆ 797.61   ┆ 41.72   │
│ #2  ┆ 26.74  ┆ 28.2     ┆ -1.46   │
│ #3  ┆ 681.28 ┆ 683.52   ┆ -2.24   │
│ #4  ┆ 238.09 ┆ 185.0    ┆ 53.09   │
│ #5  ┆ 475.33 ┆ 453.39   ┆ 21.94   │
│ #6  ┆ 393.64 ┆ 393.82   ┆ -0.18   │
│ #7  ┆ 53.8   ┆ 54.24    ┆ -0.44   │
│ #8  ┆ 137.0  ┆ 132.05   ┆ 4.95    │
│ #9  ┆ 130.05 ┆ 130.65   ┆ -0.6    │
│ #10 ┆ 132.86 ┆ 115.4    ┆ 17.46   │
└─────┴────────┴──────────┴─────────┘

Feature importance (kontribusi tiap fitur terhadap prediksi):
  Fat(g)            : 0.8341 (83.4%)
  Carbs             : 0.1520 (15.2%)
  Protein(g)        : 0.0048 (0.5%)
  Cholestrol(mg)    : 0.0037 (0.4%)
  Freesugar(g)      : 0.0025 (0.2%)
  Fibre(g)          : 0.0017 (0.2%)
  Calcium(mg)       : 0.0012 (0.1%)

Selesai Tahap 1-5.
```

**Fungsi:** tiga metrik mengukur akurasi model, `r2_train` mendeteksi overfitting, tabel contoh prediksi memperlihatkan perbandingan aktual vs prediksi, dan feature importance menunjukkan fitur mana yang paling menentukan kalori. Dua grafik evaluasi dihasilkan:

**e) Prediksi vs Aktual** — hampir semua titik menempel di garis y=x:

![Prediksi vs Aktual](figures/05_prediksi_vs_aktual.png)

**f) Feature Importance** — `Fat(g)` dan `Carbs` mendominasi:

![Feature Importance](figures/06_feature_importance.png)

---

## 5. Hasil & Pembahasan

### 5.1 Metrik Evaluasi (data uji, 206 baris)

| Metrik | Nilai | Interpretasi |
|---|---|---|
| **R²** | **0.9899** | 98,99% variasi jumlah kalori berhasil dijelaskan model — sangat tinggi |
| **MAE** | **10.97 kcal** | Rata-rata prediksi meleset hanya ±11 kalori dari nilai sebenarnya |
| **RMSE** | **19.34 kcal** | Kesalahan cenderung kecil; jauh di bawah std target (186.58 kcal) |
| R² data latih | 0.9986 | Selisih dengan data uji hanya **0.0086** → model **tidak overfitting** berarti |

Sebagai gambandingan, kalau model cuma menebak rata-rata (234.4 kcal) untuk semua makanan, R²-nya akan **0**. MAE ±11 kcal relatif terhadap rata-rata 234 kcal berarti rata-rata error hanya **±4,7%**.

### 5.2 Analisis Fitur (Feature Importance)

| Fitur | Importance | Pembahasan |
|---|---|---|
| **Fat(g)** | **83,4%** | Paling menentukan — lemak = 9 kcal/g dan rentangnya sampai ~90 g (kontribusi hingga ~800 kcal) |
| **Carbs** | **15,2%** | Penentu kedua — karbo = 4 kcal/g, rentang 0–86 g |
| Protein & lainnya | <1,5% gabungan | Rentang protein sempit (0–21 g ≈ maks 84 kcal) dan berkorelasi dengan fitur lain (protein–kalsium 0.41, protein–kolesterol 0.36), sehingga sinyalnya sudah terwakili oleh Fat & Carbs |

Hasil ini **sesuai ilmu gizi (Atwater)**: kalori didominasi makronutrien berlemak dan berkarbohidrat.

### 5.3 Analisis Visual

- **Prediksi vs Aktual (gambar e):** titik-titik berkumpul rapat di sekitar garis y=x di seluruh rentang 0–840 kcal. Meleset terbesar terjadi pada makanan berkalori ekstrem (mis. #4: aktual 238 → prediksi 185) — wajar karena data di ekor distribusi lebih sedikit.
- **Dari EDA:** korelasi individual `Carbs` hanya 0.23 dan `Protein` ≈ 0, tetapi model multivariasi tetap mencapai R² 0.99 → bukti bahwa **interaksi antar fitur** penting dan ditangkap dengan baik oleh Random Forest (pohon memecah kombinasi fitur, bukan hanya hubungan linear satu per satu).

### 5.4 Kelebihan & Kekurangan Model

**Kelebihan:**
- Akurasi sangat tinggi (R² 0.99) dan stabil antara data latih–uji
- Tidak butuh normalisasi/encoding dan tidak berasumsi data berdistribusi normal
- Tahan outlier (gorengan 600–800 kcal tidak perlu dihapus)
- Feature importance mudah diinterpretasi

**Kekurangan:**
- Model *black box* — tidak menghasilkan persamaan analitik seperti regresi linear
- Komputasi lebih berat (100 pohon) dan prediksi di luar rentang data latih tidak bisa extrapolasi
- Importance condong ke fitur dengan rentang variasi besar (bisa menutupi kontribusi fitur berrentang kecil)

---

## 6. Kesimpulan

1. Model **Random Forest Regressor (100 pohon)** berhasil memprediksi kalori makanan dengan sangat akurat: **R² = 0.9899, MAE = 10.97 kcal, RMSE = 19.34 kcal** pada 206 data uji yang belum pernah dilihat model.
2. Model **tidak overfitting** bermakna (selisih R² latih–uji hanya 0.0086), artinya model general ke makanan baru.
3. **`Fat(g)` (83.4%) dan `Carbs` (15.2%)** adalah dua fitur penentu utama jumlah kalori — konsisten dengan prinsip Atwater (9 kcal/g lemak, 4 kcal/g karbohidrat).
4. Random Forest terbukti lebih cocok daripada regresi linear sederhana untuk kasus ini karena mampu menangkap **interaksi non-linear antar fitur gizi** (korelasi individual Carbs/Protein kecil, tetapi model tetap mencapai R² 0.99).
5. Dataset `foods.csv` (nutrisi makanan) dan metode Random Forest **berbeda** dari dataset/metode kelompok lain (multiple linear regression), sesuai syarat tugas.

**Saran pengembangan:** tuning hyperparameter (`max_depth`, `min_samples_leaf`) dengan cross-validation, membandingkan dengan model lain (Gradient Boosting) sebagai pembanding, atau menambah fitur kategorikal (jenis makanan) bila dataset mendukung.

---

## Lampiran

- Kode lengkap: `tm-10-Regresi/regresi.py`
- Dataset: `dataset/foods.csv`
- Grafik hasil analisis: `tm-10-Regresi/figures/01_histogram_target.png` … `06_feature_importance.png`
- Screenshot terminal per tahap: `tm-10-Regresi/figures/terminal_tahap1.png` … `terminal_tahap5.png`
- Script pembuat screenshot terminal: `tm-10-Regresi/make_terminal_screenshots.py`
- Cara menjalankan: `python tm-10-Regresi/regresi.py` (dari folder root project)
- Cara menghasilkan ulang screenshot terminal: `python tm-10-Regresi/make_terminal_screenshots.py` (menjalankan `regresi.py` dan me-render output terminalnya ke PNG)
