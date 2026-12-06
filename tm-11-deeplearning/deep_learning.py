# ============================================================
# Tugas Deep Learning - Pertemuan 12
# Dataset : dataset/BlaBla.xlsx
# Metode  : Klasifikasi Neural Network (TensorFlow/Keras)
# File    : deep_learning.py -> 12 langkah sesuai modul
#
# Dataset ini SESUAI modul:
#   - Variabel Input  : Umur, B, C, ..., M
#   - Variabel Output : N  (biner 0/1)
#   - Encoding Umur   : 1 = <=20, 2 = 21-30, 3 = 31-40, 4 = 41-50, 5 = >50
# ============================================================

import sys
from pathlib import Path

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
import tensorflow as tf

# Agar aman mencetak karakter non-ASCII di konsol Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[1]          # root project
DATASET_PATH = BASE_DIR / "dataset" / "BlaBla.xlsx"
FIG_DIR = Path(__file__).resolve().parent / "figures"   # hasil plot untuk laporan
FIG_DIR.mkdir(exist_ok=True)

# Bersihkan figure lama agar tidak tersisa gambar dari dataset sebelumnya
for old in FIG_DIR.glob("*.png"):
    old.unlink()

# Reproducibilitas hasil
import random
tf.random.set_seed(42)
np.random.seed(42)
random.seed(42)

sns.set_theme(style="whitegrid")


# ============================================================
# 1. IMPORT LIBRARY
# ============================================================
print("=" * 60)
print("1. IMPORT LIBRARY")
print("=" * 60)
print("pandas, numpy, seaborn, matplotlib")
print("sklearn: train_test_split, StandardScaler,")
print("         confusion_matrix, classification_report")
print("tensorflow.keras: Sequential, Dense")
print("polars: load & preprocessing data")


# ============================================================
# 2. LOAD DATASET
# ============================================================
print("\n" + "=" * 60)
print("2. LOAD DATASET")
print("=" * 60)

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    df = pl.read_excel(DATASET_PATH)

print(f"Dataset : {DATASET_PATH.name}")
print(f"Shape   : {df.shape}  (baris x kolom)")
print(f"Kolom   : {df.columns}")
print("\n5 data pertama:")
print(df.head(5))


# ============================================================
# 3. PISAHKAN FITUR DAN LABEL
# ============================================================
print("\n" + "=" * 60)
print("3. PISAHKAN FITUR DAN LABEL")
print("=" * 60)

ID_COL = "A"          # kolom identitas (5 nilai), bukan fitur
TARGET = "N"          # variabel output (biner 0/1)

# Drop kolom identitas A dan pastikan label N bertipe integer
df = df.drop(ID_COL).with_columns(pl.col(TARGET).cast(pl.Int64))

fitur_biner = [c for c in "BCDEFGHIJKLM"]           # kolom B sampai M
print("Variabel Input : UMUR_TAHUN, " + ", ".join(fitur_biner))
print("Variabel Output: N (biner 0/1)")
print(f"Kolom '{ID_COL}' di-drop (identifier). Kolom 'M' dipertahankan (sesuai modul).")

dist = df[TARGET].value_counts().sort(TARGET)
print("\nDistribusi kelas label N:")
for row in dist.iter_rows():
    print(f"  N = {row[0]}: {row[1]} data ({row[1] / df.height * 100:.1f}%)")


# ============================================================
# 4. LAKUKAN ENCODING UMUR (1-5 sesuai modul)
# ============================================================
print("\n" + "=" * 60)
print("4. LAKUKAN ENCODING UMUR")
print("=" * 60)

print("Aturan encoding Umur:")
print("  1 = <= 20    2 = 21-30    3 = 31-40    4 = 41-50    5 = > 50")

df = df.with_columns(
    pl.when(pl.col("UMUR_TAHUN") <= 20).then(1)
    .when(pl.col("UMUR_TAHUN") <= 30).then(2)
    .when(pl.col("UMUR_TAHUN") <= 40).then(3)
    .when(pl.col("UMUR_TAHUN") <= 50).then(4)
    .when(pl.col("UMUR_TAHUN") > 50).then(5)
    .otherwise(None)
    .alias("UMUR_KATEGORI")
)

enc_dist = df["UMUR_KATEGORI"].value_counts().sort("UMUR_KATEGORI")
print("\nDistribusi hasil encoding:")
for row in enc_dist.iter_rows():
    if row[0] is not None:
        print(f"  Umur kategori {row[0]}: {row[1]} data")
n_invalid = df["UMUR_KATEGORI"].null_count()
print(f"  Nilai tidak valid (null): {n_invalid} data")


# ============================================================
# 5. PREPROCESSING DATA (missing value, outlier, duplikat)
# ============================================================
print("\n" + "=" * 60)
print("5. PREPROCESSING DATA")
print("=" * 60)

# --- 5a. Missing value / nilai tidak valid pada umur ---
n_before = df.height
df = df.drop_nulls(subset=["UMUR_KATEGORI"])
print(f"Menghapus baris dengan UMUR_TAHUN tidak valid (mis. 'Y'): "
      f"{n_before - df.height} baris dihapus ({n_before} -> {df.height})")

null_count = df.null_count()
total_nulls = null_count.sum_horizontal().item()
print(f"Missing value setelah pembersihan: {total_nulls}"
      + (" (bersih)" if total_nulls == 0 else " <- masih ada!"))

# --- 5b. Deteksi outlier (IQR) pada umur asli — hanya dideteksi ---
q1 = df["UMUR_TAHUN"].quantile(0.25)
q3 = df["UMUR_TAHUN"].quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
n_outlier = df.filter((pl.col("UMUR_TAHUN") < low) | (pl.col("UMUR_TAHUN") > high)).height
print(f"\nDeteksi outlier UMUR_TAHUN (IQR): batas [{low:.1f}, {high:.1f}] "
      f"-> {n_outlier} outlier (TIDAK dihapus)")
print("Fitur B-M & umur kategorikal bersifat biner/ordinal -> outlier tidak relevan.")

# --- 5c. Hapus duplikat ---
n_before = df.height
df = df.unique(maintain_order=True)
print(f"\nMenghapus baris duplikat persis: {n_before - df.height} baris dihapus "
      f"({n_before} -> {df.height})")

# Drop kolom umur asli, sisakan versi kategorikal
df = df.drop("UMUR_TAHUN")

feature_cols = ["UMUR_KATEGORI"] + fitur_biner
print(f"\nFitur final ({len(feature_cols)} kolom): {feature_cols}")
print(f"Label: {TARGET}")


# ============================================================
# 5d. Visualisasi distribusi (untuk laporan)
# ============================================================
df_pd = pd.DataFrame(df.to_dicts())

# Distribusi label N
plt.figure(figsize=(6.5, 4.5))
sns.countplot(x="N", data=df_pd, hue="N", palette="viridis", legend=False)
plt.title("Distribusi Label N")
plt.xlabel("Kelas N")
plt.ylabel("Jumlah Data")
for i, v in enumerate(df_pd["N"].value_counts().sort_index()):
    plt.text(i, v + 5, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_distribusi_kelas.png", dpi=150)
plt.close()
print(f"\nTersimpan: {FIG_DIR / '01_distribusi_kelas.png'}")

# Distribusi umur setelah encoding
plt.figure(figsize=(7, 4.5))
sns.countplot(x="UMUR_KATEGORI", data=df_pd, hue="UMUR_KATEGORI",
              palette="crest", legend=False)
plt.title("Distribusi Umur Setelah Encoding (1-5)")
plt.xlabel("Kategori Umur (1=<=20 ... 5=>50)")
plt.ylabel("Jumlah Data")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_distribusi_umur.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '02_distribusi_umur.png'}")


# ============================================================
# 6. SPLIT DATA (80% train, 20% test)
# ============================================================
print("\n" + "=" * 60)
print("6. SPLIT DATA")
print("=" * 60)

X = df.select(feature_cols).to_numpy().astype("float64")
y = df[TARGET].to_numpy().astype("int64")   # 0/1 untuk Keras

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Data training: {X_train.shape[0]} baris ({X_train.shape[0] / len(X) * 100:.0f}%)")
print(f"Data testing : {X_test.shape[0]} baris ({X_test.shape[0] / len(X) * 100:.0f}%)")
print("test_size=0.2, random_state=42, stratify=y (menjaga proporsi kelas timpang)")
print("\nDistribusi kelas training:", dict(zip(*np.unique(y_train, return_counts=True))))
print("Distribusi kelas testing :", dict(zip(*np.unique(y_test, return_counts=True))))


# ============================================================
# 7. BANGUN MODEL KLASIFIKASI
# ============================================================
print("\n" + "=" * 60)
print("7. BANGUN MODEL KLASIFIKASI")
print("=" * 60)

model = Sequential([
    Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
    Dense(16, activation="relu"),
    Dense(2, activation="softmax"),      # 2 kelas: 0 dan 1
])

model.summary()
print("Arsitektur: Input(13 fitur) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(2, Softmax)")


# ============================================================
# 8. COMPILE DAN TRAIN
# ============================================================
print("\n" + "=" * 60)
print("8. COMPILE DAN TRAIN")
print("=" * 60)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Standarisasi fitur: HANYA fit pada data training
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("Compile: optimizer=adam, loss=sparse_categorical_crossentropy")
print("StandardScaler: fit hanya pada data training, lalu transform ke train & test")

history = model.fit(
    X_train_s, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=2,
)

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(history.history["accuracy"], label="Training")
ax1.plot(history.history["val_accuracy"], label="Validation")
ax1.set_title("Akurasi per Epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax2.plot(history.history["loss"], label="Training")
ax2.plot(history.history["val_loss"], label="Validation")
ax2.set_title("Loss per Epoch")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "03_training_history.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '03_training_history.png'}")


# ============================================================
# 9. EVALUASI
# ============================================================
print("\n" + "=" * 60)
print("9. EVALUASI")
print("=" * 60)

loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
final_train_acc = history.history["accuracy"][-1]
final_val_acc = history.history["val_accuracy"][-1]

print(f"Loss data testing : {loss:.4f}")
print(f"Akurasi data testing : {acc * 100:.2f}%")
print(f"Akurasi data training (epoch terakhir): {final_train_acc * 100:.2f}%")
print(f"Akurasi validation (epoch terakhir)   : {final_val_acc * 100:.2f}%")
print(f"Selisih train vs test: {(final_train_acc - acc) * 100:.2f}% (cek overfitting)")


# ============================================================
# 10-11. CONFUSION MATRIX
# ============================================================
print("\n" + "=" * 60)
print("10-11. CONFUSION MATRIX")
print("=" * 60)

y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
target_names = ["N=0", "N=1"]

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (baris = aktual, kolom = prediksi):")
print(f"{'':>8}", " ".join(f"{n:>8}" for n in target_names))
for i, row in enumerate(cm):
    print(f"{target_names[i]:>8}", " ".join(f"{v:>8}" for v in row))

plt.figure(figsize=(6.5, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=target_names, yticklabels=target_names,
    linewidths=0.5,
)
plt.title("Confusion Matrix - Data Testing")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_confusion_matrix.png", dpi=150)
plt.close()
print(f"Tersimpan: {FIG_DIR / '04_confusion_matrix.png'}")


# ============================================================
# 12. LAPORAN KLASIFIKASI
# ============================================================
print("\n" + "=" * 60)
print("12. LAPORAN KLASIFIKASI")
print("=" * 60)

print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

print("Selesai semua langkah 1-12.")
