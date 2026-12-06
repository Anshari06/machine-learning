# =============================================================
# MODUL 13 - CLUSTERING (K-MODES)
# Dataset : StudentPerformanceFactors.csv
# Jalankan: pip install kmodes pandas numpy matplotlib seaborn scikit-learn
#           python clustering_kmodes.py
# Semua gambar tersimpan otomatis di folder "hasil/"
# =============================================================
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # hapus baris ini jika ingin plt.show() muncul di Jupyter/VSCode
import matplotlib.pyplot as plt
import seaborn as sns
from kmodes.kmodes import KModes
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.stats import chi2_contingency

os.makedirs("hasil", exist_ok=True)
plt.style.use("fivethirtyeight")

def simpan(nama):
    plt.savefig(f"hasil/{nama}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

# ------------------------------------------------------------
# 1. Import data
# ------------------------------------------------------------
print("\n=== [2] IMPORT DATA ===")
df = pd.read_csv("StudentPerformanceFactors.csv")
print(df.head())

# 2. Bentuk data
print("\n=== [3] BENTUK DATA ===")
print("Shape:", df.shape)
print(df.dtypes)

# 3. Statistik deskriptif (numerik + kategorikal)
print("\n=== [4] STATISTIK DESKRIPTIF ===")
print(df.describe().T)
print(df.describe(include=["object", "string"]).T)

# 4. Cek null
print("\n=== [5] CEK NULL ===")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 5. Cek outlier (IQR) - hanya kolom numerik
print("\n=== [6] CEK OUTLIER (IQR) ===")
num_cols = df.select_dtypes(include=np.number).columns.tolist()
for c in num_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    print(f"{c:20s}: {n_out} outlier")

plt.figure(figsize=(15, 6))
sns.boxplot(data=df[num_cols], orient="h")
plt.title("Boxplot Fitur Numerik (Cek Outlier)")
simpan("01_boxplot_outlier")

# ------------------------------------------------------------
# PRA-PEMROSESAN KHUSUS K-MODES
# K-Modes hanya untuk data KATEGORIKAL -> pakai kolom bertipe object.
# Missing value diisi modus (nilai yang paling sering muncul).
# ------------------------------------------------------------
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
print("\nFitur kategorikal yang dipakai:", cat_cols)

dfc = df[cat_cols].copy()
for c in cat_cols:
    dfc[c] = dfc[c].fillna(dfc[c].mode()[0])
print("Sisa null setelah imputasi modus:", dfc.isnull().sum().sum())

# 6. Visual masing-masing fitur (pengganti histplot -> countplot untuk kategorikal)
print("\n=== [7] VISUAL FITUR ===")
fig, axes = plt.subplots(4, 4, figsize=(20, 16))
for ax, c in zip(axes.ravel(), cat_cols):
    sns.countplot(x=c, data=dfc, ax=ax, hue=c, legend=False)
    ax.set_title(f"Countplot {c}", fontsize=11)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
plt.tight_layout()
simpan("02_countplot_fitur")

# 7. Relasi antar fitur (pengganti regplot -> heatmap Cramer's V)
print("\n=== [8] RELASI ANTAR FITUR ===")
def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct)[0]
    n = ct.values.sum()
    k = min(ct.shape) - 1
    return np.sqrt(chi2 / (n * k)) if k > 0 else 0

cv = pd.DataFrame(index=cat_cols, columns=cat_cols, dtype=float)
for a in cat_cols:
    for b in cat_cols:
        cv.loc[a, b] = cramers_v(dfc[a], dfc[b])
plt.figure(figsize=(12, 10))
sns.heatmap(cv, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title("Asosiasi Antar Fitur Kategorikal (Cramer's V)")
simpan("03_heatmap_asosiasi")

# 8. Sebaran berdasarkan Gender (pengganti scatter Gender)
print("\n=== [9] SEBARAN PER GENDER ===")
plt.figure(figsize=(15, 8))
sns.countplot(x="Motivation_Level", hue="Gender", data=dfc,
              order=["Low", "Medium", "High"])
plt.title("Motivation_Level berdasarkan Gender")
simpan("04_motivation_vs_gender")

# ------------------------------------------------------------
# 9. Elbow method untuk K-Modes (cost = total dissimilarity)
# ------------------------------------------------------------
print("\n=== [10] ELBOW METHOD ===")
X = dfc.values
cost = []
for k in range(1, 11):
    km = KModes(n_clusters=k, init="Huang", n_init=10, random_state=111)
    km.fit(X)
    cost.append(km.cost_)
    print(f"k={k:2d}  cost={km.cost_:.0f}")

plt.figure(figsize=(15, 6))
plt.plot(range(1, 11), cost, "o")
plt.plot(range(1, 11), cost, "-", alpha=0.5)
plt.xlabel("Number of Clusters"), plt.ylabel("Cost (Dissimilarity)")
plt.title("Elbow Method K-Modes")
simpan("05_elbow_kmodes")

# Silhouette (jarak Hamming) sebagai pembanding untuk memilih k
Xenc = dfc.apply(lambda s: s.astype("category").cat.codes).values
sil = {}
for k in range(2, 8):
    lab = KModes(n_clusters=k, init="Huang", n_init=5, random_state=111).fit_predict(X)
    sil[k] = silhouette_score(Xenc, lab, metric="hamming")
    print(f"k={k}  silhouette(hamming)={sil[k]:.4f}")

# ------------------------------------------------------------
# 10. Bangun model K-Modes
# >>> ISI K SESUAI HASIL ELBOW (lihat grafik 05_elbow_kmodes.png) <<<
# ------------------------------------------------------------
print("\n=== [11] MEMBANGUN K-MODES ===")
K = 3   # <-- ganti jika dari grafik elbow kelompok kalian terlihat k lain
km = KModes(n_clusters=K, init="Huang", n_init=10, max_iter=100, random_state=111, verbose=0)
labels = km.fit_predict(X)
centroids = pd.DataFrame(km.cluster_centroids_, columns=cat_cols)
centroids.index.name = "Cluster"
print("Centroid (modus tiap cluster):")
print(centroids.T)
print("\nJumlah anggota tiap cluster:")
print(pd.Series(labels).value_counts().sort_index())

dfc["Cluster"] = labels
df_out = df.copy()
df_out["Cluster"] = labels
df_out.to_csv("hasil/data_dengan_cluster.csv", index=False)

# ------------------------------------------------------------
# 11-12. Visual cluster
# K-Modes tidak punya ruang jarak Euclid, jadi data di-one-hot lalu
# diproyeksikan ke 2D dengan PCA hanya untuk keperluan visualisasi.
# ------------------------------------------------------------
print("\n=== [12-13] VISUAL CLUSTER ===")
Xoh = pd.get_dummies(dfc.drop(columns="Cluster")).astype(float)
pca = PCA(n_components=2, random_state=111)
P = pca.fit_transform(Xoh)

# titik centroid diproyeksikan dengan transformasi yang sama
Coh = pd.get_dummies(centroids).reindex(columns=Xoh.columns, fill_value=0).astype(float)
Pc = pca.transform(Coh)

plt.figure(figsize=(15, 7))
warna = sns.color_palette("Set1", K)
for k in range(K):
    plt.scatter(P[labels == k, 0], P[labels == k, 1], s=40, alpha=0.35,
                color=warna[k], label=f"Cluster {k}")
plt.scatter(Pc[:, 0], Pc[:, 1], s=450, c="black", marker="X", edgecolors="white", label="Centroid (modus)")
plt.xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title(f"Visualisasi Cluster K-Modes (K={K}, proyeksi PCA)")
plt.legend(loc="lower right")
simpan("06_visual_cluster")

# Profil tiap cluster: proporsi kategori per fitur
fig, axes = plt.subplots(4, 4, figsize=(22, 16))
for ax, c in zip(axes.ravel(), cat_cols):
    sns.countplot(x=c, hue="Cluster", data=dfc, ax=ax, palette="viridis")
    ax.set_title(c, fontsize=11); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="C", fontsize=8)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
plt.tight_layout()
simpan("07_profil_cluster")

# Rata-rata fitur numerik per cluster (interpretasi: nilai ujian, jam belajar, dll)
print("\n=== RATA-RATA FITUR NUMERIK PER CLUSTER ===")
profil_num = df_out.groupby("Cluster")[num_cols].mean().round(2)
print(profil_num)
profil_num.to_csv("hasil/profil_numerik_cluster.csv")

# ------------------------------------------------------------
# 13. Silhouette Score (metrik Hamming, cocok untuk data kategorikal)
# ------------------------------------------------------------
print("\n=== [14] SILHOUETTE SCORE ===")
score = silhouette_score(Xenc, labels, metric="hamming")
print("Silhouette Score:", score)
print("Cost K-Modes   :", km.cost_)
