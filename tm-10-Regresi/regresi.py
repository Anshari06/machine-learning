# ============================================================
# Tugas Regresi Kelompok xxx
# Dataset : dataset/foods.csv (Food Nutrition Dataset)
# Metode  : Random Forest Regressor (Tahap 4 dst.)
# File    : regresi.py  -> Tahap 1-3 (Data Understanding, EDA, Preprocessing)
# ============================================================

import sys
from pathlib import Path

import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Agar aman mencetak karakter non-ASCII di konsol Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[1]          # root project
DATASET_PATH = BASE_DIR / "dataset" / "foods.csv"
FIG_DIR = Path(__file__).resolve().parent / "figures"   # hasil plot untuk laporan
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ============================================================
# TAHAP 1 — DATA UNDERSTANDING
# ============================================================
print("=" * 60)
print("TAHAP 1 — DATA UNDERSTANDING")
print("=" * 60)

df = pl.read_csv(DATASET_PATH)

print(f"Shape dataset: {df.shape}  (baris x kolom)")
print(f"Nama kolom    : {df.columns}")
print("\nTipe data:")
print(df.dtypes)

# --- Missing values ---
null_count_df = df.null_count()
total_nulls = null_count_df.sum_horizontal().item()
if total_nulls > 0:
    print(f"\nTerdapat {total_nulls} missing values:")
    print(null_count_df)
else:
    print("\nMissing values: TIDAK ADA (0)")

# --- Duplikat ---
n_dup = df.height - df.unique().height
print(f"Baris duplikat persis: {n_dup}")

# --- Statistik deskriptif ---
print("\nStatistik deskriptif:")
print(df.describe())

print("\n5 data pertama:")
print(df.head(5))


# ============================================================
# TAHAP 2 — EDA & VISUALISASI
# ============================================================
print("\n" + "=" * 60)
print("TAHAP 2 — EDA & VISUALISASI")
print("=" * 60)

# Konversi ke pandas untuk plotting (seaborn) tanpa butuh pyarrow
df_pd = pd.DataFrame(df.to_dicts())

TARGET = "Energy kcal"

# --- 2.1 Histogram distribusi target ---
plt.figure(figsize=(8, 5))
sns.histplot(df_pd[TARGET], bins=40, kde=True, color="steelblue")
plt.title("Distribusi Energy kcal (Kalori) per Makanan")
plt.xlabel("Energy kcal")
plt.ylabel("Frekuensi")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_histogram_target.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '01_histogram_target.png'}")

# --- 2.2 Heatmap korelasi ---
num_cols = df_pd.select_dtypes("number").columns
corr = df_pd[num_cols].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Heatmap Korelasi Antar Fitur Gizi dengan Target")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_heatmap_korelasi.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '02_heatmap_korelasi.png'}")

# --- 2.3 Scatter: fitur gizi utama vs target ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, fitur in zip(axes, ["Fat(g)", "Carbs", "Protein(g)"]):
    sns.scatterplot(data=df_pd, x=fitur, y=TARGET, ax=ax, alpha=0.6, s=30, color="teal")
    ax.set_title(f"{fitur} vs {TARGET}")
fig.suptitle("Scatter Plot Fitur Gizi vs Energy kcal", y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_scatter_fitur.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Tersimpan: {FIG_DIR / '03_scatter_fitur.png'}")

# --- 2.4 Boxplot target (deteksi outlier) ---
plt.figure(figsize=(8, 4))
sns.boxplot(x=df_pd[TARGET], color="salmon")
plt.title("Boxplot Energy kcal (Deteksi Outlier)")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_boxplot_target.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '04_boxplot_target.png'}")

print("\nKorelasi tiap fitur dengan target:")
print(corr[TARGET].sort_values(ascending=False))


# ============================================================
# TAHAP 3 — PREPROCESSING & SPLIT DATA
# ============================================================
print("\n" + "=" * 60)
print("TAHAP 3 — PREPROCESSING & SPLIT DATA")
print("=" * 60)

# --- 3.1 Drop kolom identitas (nama makanan bukan fitur numerik) ---
df_model = df.drop("Food Items")
print("Kolom 'Food Items' di-drop (hanya nama makanan/identifier).")
print(f"Kolom tersisa: {df_model.columns}")

# --- 3.2 Pisahkan fitur (X) dan target (y) dengan polars ---
feature_cols = [c for c in df_model.columns if c != TARGET]
X = df_model.select(feature_cols)   # polars DataFrame: fitur gizi
y = df_model.select([TARGET])       # polars DataFrame: target

print(f"\nFitur (X): {feature_cols}  -> {len(feature_cols)} kolom")
print(f"Target (y): {TARGET}")

# --- 3.3 Cek missing value setelah split (polars) ---
n_null = X.null_count().sum_horizontal().item() + y.null_count().sum_horizontal().item()
assert n_null == 0, "Masih ada missing values!"
print("Cek missing values: bersih (0)")

# --- 3.4 Train/Test split 80/20 ---
# scikit-learn butuh array numerik -> konversi sekali dari polars
X_arr = X.to_numpy()
y_arr = y.to_numpy().ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X_arr, y_arr, test_size=0.2, random_state=42
)

print(f"\nData latih  : {X_train.shape[0]} baris ({X_train.shape[0]/len(X_arr)*100:.0f}%)")
print(f"Data uji    : {X_test.shape[0]} baris ({X_test.shape[0]/len(X_arr)*100:.0f}%)")
print("random_state=42, test_size=0.2")

print("\nPreview X_train (5 baris pertama):")
print(pl.DataFrame(X_train[:5], schema=feature_cols, orient="row"))
print("\nPreview y_train (5 pertama):")
print(y_train[:5])


# ============================================================
# TAHAP 4 — PEMODELAN (RANDOM FOREST REGRESSOR)
# ============================================================
print("\n" + "=" * 60)
print("TAHAP 4 — PEMODELAN (RANDOM FOREST REGRESSOR)")
print("=" * 60)

model = RandomForestRegressor(
    n_estimators=100,    # jumlah pohon dalam hutan
    random_state=42,     # agar hasil bisa direproduksi
    n_jobs=-1,           # gunakan semua core CPU
)
model.fit(X_train, y_train)
print("Model dilatih: RandomForestRegressor(n_estimators=100, random_state=42)")
print(f"Jumlah pohon terlatih: {len(model.estimators_)}")

# Prediksi pada data uji (belum pernah dilihat model)
y_pred = model.predict(X_test)
# Prediksi pada data latih (untuk cek overfitting)
y_pred_train = model.predict(X_train)
print(f"Prediksi selesai: {len(y_pred)} data uji, {len(y_pred_train)} data latih.")


# ============================================================
# TAHAP 5 — EVALUASI MODEL
# ============================================================
print("\n" + "=" * 60)
print("TAHAP 5 — EVALUASI MODEL")
print("=" * 60)

# --- 5.1 Metrik evaluasi ---
r2_test = r2_score(y_test, y_pred)
r2_train = r2_score(y_train, y_pred_train)
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

print("--- Metrik pada DATA UJI (206 baris) ---")
print(f"R2   : {r2_test:.4f}   (proporsi variasi kalori yang bisa dijelaskan model)")
print(f"MAE  : {mae:.2f} kcal (rata-rata selisih prediksi vs aktual)")
print(f"RMSE : {rmse:.2f} kcal (selisih yang menalti kesalahan besar)")
print(f"R2 data latih: {r2_train:.4f}  -> selisih vs data uji: {r2_train - r2_test:.4f} (cek overfitting)")

# --- 5.2 Contoh prediksi pada 10 data uji pertama ---
print("\nContoh prediksi (10 data uji pertama):")
contoh = pl.DataFrame({
    "No": [f"#{i+1}" for i in range(10)],
    "Aktual": np.round(y_test[:10], 2),
    "Prediksi": np.round(y_pred[:10], 2),
    "Selisih": np.round(y_test[:10] - y_pred[:10], 2),
})
print(contoh)

# --- 5.3 Feature importance ---
print("\nFeature importance (kontribusi tiap fitur terhadap prediksi):")
imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
for fitur, nilai in imp.items():
    print(f"  {fitur:<18}: {nilai:.4f} ({nilai*100:.1f}%)")

# --- 5.4 Plot: Prediksi vs Aktual ---
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.6, s=35, color="teal", edgecolor="white")
batas = [0, max(y_test.max(), y_pred.max()) * 1.03]
plt.plot(batas, batas, "r--", lw=1.5, label="Garis y = x (prediksi sempurna)")
plt.xlabel("Aktual (Energy kcal)")
plt.ylabel("Prediksi (Energy kcal)")
plt.title(f"Prediksi vs Aktual — Data Uji (R2 = {r2_test:.3f})")
plt.legend()
plt.xlim(batas)
plt.ylim(batas)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_prediksi_vs_aktual.png", dpi=150)
plt.close()
print(f"\nTersimpan: {FIG_DIR / '05_prediksi_vs_aktual.png'}")

# --- 5.5 Plot: Feature importance ---
plt.figure(figsize=(8, 5))
imp.plot(kind="barh", color="steelblue")
plt.xlabel("Importance")
plt.title("Feature Importance — Random Forest Regressor")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_feature_importance.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '06_feature_importance.png'}")

print("\nSelesai Tahap 1-5.")

