# ============================================================
# make_docx.py — Membangun Laporan_Regresi.docx dari naskah
# (struktur sama dengan Laporan_Regresi.md, narasi dipadatkan)
# ============================================================
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
OUT = BASE / "Laporan_Regresi.docx"

doc = Document()

# ---------- gaya dasar ----------
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
# pastikan font CJK/karakter khusus tidak jatuh ke default
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

for name, size, color in [("Heading 1", 15, "1F3864"), ("Heading 2", 12.5, "2E5496")]:
    h = doc.styles[name]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.color.rgb = RGBColor.from_string(color)


def para(text, bold=False, italic=False, size=None, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def codeblock(text, size=8.5):
    """Blok kode/output dengan shading abu-abu + font Consolas."""
    for ln in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.3)
        r = p.add_run(ln if ln else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(size)
        # shading paragraf
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        p._p.get_or_add_pPr().append(shd)


def table(rows, header=True, widths=None, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(val)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(size)
                    if header and i == 0:
                        r.bold = True
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(name, width_cm, caption):
    path = FIG / name
    if not path.exists():
        para(f"[GAMBAR HILANG: {name}]", italic=True)
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = para(caption, italic=True, size=9)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ================= JUDUL =================
t = doc.add_heading("Prediksi Kalori Makanan (Energy kcal) Menggunakan Random Forest Regressor", 0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER

para("Kelompok: xxx", bold=True)
para("Anggota: (isi nama & NIM)")
para("Kelas: (isi kelas)   |   Mata Kuliah: Machine Learning")
para("Metode: Random Forest Regressor   |   Dataset: foods.csv (1028 makanan)")
doc.add_paragraph()

# ================= 1. PENDAHULUAN =================
doc.add_heading("1. Pendahuluan", 1)
para(
    "Laporan ini membangun model regresi untuk memprediksi jumlah kalori suatu makanan "
    "(kolom Energy kcal) dari kandungan gizinya: karbohidrat, protein, lemak, gula bebas, "
    "serat, kolesterol, dan kalsium. Kalori tidak ditentukan satu fitur saja, melainkan "
    "kombinasi makronutrien — prinsip Atwater menyebut kalori mendekati 4×karbo + 4×protein "
    "+ 9×lemak. Hubungan seperti ini tidak sepenuhnya linear per fitur, sehingga cocok "
    "ditangani Random Forest."
)
para(
    "Dua syarat tugas dipenuhi: dataset foods.csv (nutrisi 1028 makanan, sumber HuggingFace "
    "adarshzolekar/foods-nutrition-dataset) berbeda dari dataset kelompok lain, dan metode "
    "yang dipakai adalah Random Forest Regressor, bukan multiple linear regression."
)

# ================= 2. DESKRIPSI DATASET =================
doc.add_heading("2. Deskripsi Dataset", 1)
para(
    "Dataset berukuran 1028 baris × 9 kolom, tanpa missing value dan tanpa duplikat, "
    "sehingga tidak perlu imputasi maupun pembersihan baris. Kolom Food Items hanya nama "
    "makanan dan tidak dipakai sebagai fitur."
)
table([
    ["Kolom", "Tipe", "Keterangan"],
    ["Food Items", "String", "Nama makanan (identifier, bukan fitur)"],
    ["Energy kcal", "Float", "TARGET — jumlah kalori"],
    ["Carbs", "Float", "Karbohidrat (g)"],
    ["Protein(g)", "Float", "Protein (g)"],
    ["Fat(g)", "Float", "Lemak (g)"],
    ["Freesugar(g)", "Float", "Gula bebas (g)"],
    ["Fibre(g)", "Float", "Serat (g)"],
    ["Cholestrol(mg)", "Float", "Kolesterol (mg)"],
    ["Calcium(mg)", "Float", "Kalsium (mg)"],
], widths=[4, 2.5, 8.5])
para(
    "Target berkisar 6,61–839,33 kcal dengan rata-rata 234,40 dan median 177,10 "
    "(std 186,58). Distribusinya condong ke kanan: mayoritas makanan 50–300 kcal, dengan "
    "ekor panjang untuk makanan tinggi lemak. Outlier tidak dihapus karena makanan "
    "berkalori ekstrem memang valid."
)

# ================= 3. METODOLOGI =================
doc.add_heading("3. Metodologi", 1)
table([
    ["Tahap", "Isi"],
    ["1. Data Understanding", "Load data (polars), cek tipe, missing, duplikat, statistik deskriptif"],
    ["2. EDA & Visualisasi", "Histogram, heatmap korelasi, scatter, boxplot"],
    ["3. Preprocessing & Split", "Drop kolom identifier, pisah X/y, split 80/20 (random_state=42)"],
    ["4. Pemodelan", "RandomForestRegressor(n_estimators=100, random_state=42)"],
    ["5. Evaluasi", "R², MAE, RMSE, prediksi vs aktual, feature importance"],
], widths=[5, 10])
para(
    "Library: Python 3.10, polars untuk manipulasi data, matplotlib/seaborn untuk "
    "visualisasi, scikit-learn untuk pemodelan dan metrik. Script dijalankan dari root "
    "project dengan perintah python tm-10-Regresi/regresi.py."
)

# ================= 4. SOURCE CODE =================
doc.add_heading("4. Source Code dan Penjelasan per Tahap", 1)

# --- import ---
doc.add_heading("4.1 Import library", 2)
codeblock(
"""import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error"""
)
para(
    "polars dipakai untuk memuat dan memanipulasi data, matplotlib/seaborn untuk "
    "visualisasi, dan scikit-learn untuk split data, model Random Forest, serta metrik "
    "evaluasi. Baris sys.stdout.reconfigure menjaga output tetap aman di konsol Windows "
    "karena beberapa nama makanan memuat karakter non-ASCII."
)

# --- tahap 1 ---
doc.add_heading("4.2 Tahap 1 — Load data dan pemeriksaan", 2)
codeblock(
"""df = pl.read_csv(DATASET_PATH)

print(f"Shape dataset: {df.shape}  (baris x kolom)")
print(f"Nama kolom    : {df.columns}")
print(df.dtypes)

# cek missing values
null_count_df = df.null_count()
total_nulls = null_count_df.sum_horizontal().item()

# cek duplikat
n_dup = df.height - df.unique().height

print(df.describe())
print(df.head(5))"""
)
para("Output terminal (Tahap 1):", bold=True)
figure("terminal_tahap1.png", 15.5, "Gambar 1. Output terminal Tahap 1")
para(
    "Langkah ini memastikan data bersih sebelum dipakai: bentuk data, tipe kolom "
    "(semua fitur numerik), tidak ada missing value maupun duplikat. Ringkasan "
    "describe() memberi gambaran sebaran target yang dibahas di analisis."
)

# --- tahap 2 ---
doc.add_heading("4.3 Tahap 2 — EDA dan visualisasi", 2)
codeblock(
"""df_pd = pd.DataFrame(df.to_dicts())   # konversi polars -> pandas untuk seaborn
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

print(corr[TARGET].sort_values(ascending=False))"""
)
para("Output terminal (Tahap 2):", bold=True)
figure("terminal_tahap2.png", 13, "Gambar 2. Output terminal Tahap 2")
para(
    "EDA bertujuan mengenali pola data sebelum modeling. Hasil kuncinya: Fat(g) "
    "berkorelasi 0,92 dengan kalori — sinyal terkuat — sedangkan fitur lain lemah "
    "secara individual. Ini menunjukkan kalori ditentukan kombinasi fitur, bukan satu "
    "fitur tunggal, sehingga model multivariasi diperlukan."
)
figure("01_histogram_target.png", 12, "Gambar 3. Histogram distribusi kalori (condong ke kanan)")
figure("02_heatmap_korelasi.png", 13, "Gambar 4. Heatmap korelasi (Fat vs target = 0,92)")
figure("03_scatter_fitur.png", 14, "Gambar 5. Scatter fitur gizi vs kalori")
figure("04_boxplot_target.png", 11, "Gambar 6. Boxplot target (outlier >600 kcal dipertahankan)")

# --- tahap 3 ---
doc.add_heading("4.4 Tahap 3 — Preprocessing dan split data", 2)
codeblock(
"""# Drop kolom identifier (nama makanan bukan fitur numerik)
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
)"""
)
para("Output terminal (Tahap 3):", bold=True)
figure("terminal_tahap3.png", 14.5, "Gambar 7. Output terminal Tahap 3")
para(
    "Kolom Food Items didrop karena hanya nama makanan, bukan angka. Data dibagi 822 "
    "baris latih (80%) dan 206 baris uji (20%) dengan random_state=42 agar pembagian "
    "sama setiap dijalankan ulang. Data uji tidak pernah disentuh saat training, "
    "sehingga evaluasi mengukur kemampuan model pada makanan baru."
)

# --- tahap 4 ---
doc.add_heading("4.5 Tahap 4 — Pemodelan Random Forest", 2)
codeblock(
"""model = RandomForestRegressor(
    n_estimators=100,    # jumlah pohon dalam hutan
    random_state=42,     # hasil bisa direproduksi
    n_jobs=-1,           # gunakan semua core CPU
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)        # prediksi data uji
y_pred_train = model.predict(X_train) # untuk cek overfitting"""
)
para("Output terminal (Tahap 4):", bold=True)
figure("terminal_tahap4.png", 12, "Gambar 8. Output terminal Tahap 4")
para(
    "Model terdiri dari 100 pohon keputusan. Tiap pohon dilatih pada sampel acak "
    "(bootstrap) dengan subset fitur acak, lalu prediksi akhirnya adalah rata-rata "
    "seluruh pohon. Pendekatan ini menangkap hubungan non-linear dan interaksi antar "
    "fitur, tahan outlier, tidak butuh normalisasi, dan menghasilkan feature importance."
)

# --- tahap 5 ---
doc.add_heading("4.6 Tahap 5 — Evaluasi model", 2)
codeblock(
"""r2_test  = r2_score(y_test, y_pred)                       # R² data uji
r2_train = r2_score(y_train, y_pred_train)                # R² data latih
mae  = mean_absolute_error(y_test, y_pred)                # MAE
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred))) # RMSE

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
imp.plot(kind="barh", color="steelblue")"""
)
para("Output terminal (Tahap 5):", bold=True)
figure("terminal_tahap5.png", 15.5, "Gambar 9. Output terminal Tahap 5")
figure("05_prediksi_vs_aktual.png", 12, "Gambar 10. Prediksi vs aktual — titik menempel garis y = x")
figure("06_feature_importance.png", 13, "Gambar 11. Feature importance — Fat dan Carbs mendominasi")
para(
    "Tiga metrik mengukur akurasi, R² data latih dibandingkan dengan data uji untuk "
    "mendeksi overfitting, tabel contoh memperlihatkan aktual vs prediksi, dan feature "
    "importance menunjukkan fitur mana yang paling menentukan kalori."
)

# ================= 5. HASIL & PEMBAHASAN =================
doc.add_heading("5. Hasil dan Pembahasan", 1)

doc.add_heading("5.1 Metrik evaluasi (data uji, 206 baris)", 2)
table([
    ["Metrik", "Nilai", "Interpretasi"],
    ["R²", "0,9899", "98,99% variasi kalori dijelaskan model"],
    ["MAE", "10,97 kcal", "Rata-rata meleset ±11 kalori"],
    ["RMSE", "19,34 kcal", "Jauh di bawah std target (186,58 kcal)"],
    ["R² data latih", "0,9986", "Selisih 0,0086 dengan data uji — tidak overfitting"],
], widths=[3.5, 3, 8.5])
para(
    "Untuk pembanding, menebak rata-rata (234,4 kcal) untuk semua makanan menghasilkan "
    "R² = 0. MAE 11 kcal terhadap rata-rata 234 kcal berarti rata-rata galat hanya "
    "sekitar 4,7%."
)

doc.add_heading("5.2 Feature importance", 2)
table([
    ["Fitur", "Importance", "Pembahasan"],
    ["Fat(g)", "83,4%", "Lemak 9 kcal/g, rentang sampai ~90 g (kontribusi hingga ~800 kcal)"],
    ["Carbs", "15,2%", "Karbo 4 kcal/g, rentang 0–86 g"],
    ["Protein dll.", "< 1,5%", "Rentang protein sempit (0–21 g) dan berkorelasi dengan fitur lain, sinyalnya sudah terwakili Fat & Carbs"],
], widths=[3, 2.5, 9.5])
para(
    "Susunan ini sejalan dengan faktor Atwater: lemak paling padat kalori (9 kcal/g), "
    "disusul karbohidrat dan protein (4 kcal/g). Model menemukan pola gizi tersebut "
    "sendiri dari data."
)

doc.add_heading("5.3 Analisis visual", 2)
para(
    "Pada plot prediksi vs aktual, titik menempel di garis y = x sepanjang rentang "
    "0–840 kcal. Meleset terbesar ada di makanan berkalori ekstrem (mis. #4: aktual "
    "238, prediksi 185) karena data di ekor distribusi lebih sedikit. Dari sisi EDA, "
    "korelasi Carbs hanya 0,23 dan Protein mendekati 0, tetapi model tetap mencapai "
    "R² 0,99 — bukti interaksi antar fitur tertangkap Random Forest."
)

doc.add_heading("5.4 Kelebihan dan kekurangan", 2)
para(
    "Kelebihan: akurasi tinggi dan stabil antara data latih–uji, tanpa perlu "
    "normalisasi, tahan outlier, dan feature importance mudah dibaca. Kekurangan: model "
    "black box tanpa persamaan analitik, komputasi lebih berat (100 pohon), tidak bisa "
    "ekstrapolasi di luar rentang data latih, dan importance condong ke fitur berrentang "
    "besar."
)

# ================= 6. KESIMPULAN =================
doc.add_heading("6. Kesimpulan", 1)
for txt in [
    "Random Forest Regressor (100 pohon) memprediksi kalori makanan dengan R² = 0,9899, "
    "MAE = 10,97 kcal, dan RMSE = 19,34 kcal pada 206 data uji yang belum pernah dilihat model.",
    "Selisih R² latih–uji hanya 0,0086 — model tidak overfitting dan layak dipakai untuk makanan baru.",
    "Fat(g) (83,4%) dan Carbs (15,2%) adalah penentu utama kalori, konsisten dengan prinsip Atwater.",
    "Random Forest cocok untuk kasus ini karena menangkap interaksi non-linear antar fitur gizi.",
    "Dataset foods.csv dan metode Random Forest berbeda dari dataset/metode kelompok lain, sesuai syarat tugas.",
]:
    p = doc.add_paragraph(txt, style="List Number")
    p.paragraph_format.space_after = Pt(2)
para(
    "Saran pengembangan: tuning hyperparameter (max_depth, min_samples_leaf) dengan "
    "cross-validation, perbandingan dengan Gradient Boosting, atau penambahan fitur "
    "kategorikal jenis makanan bila dataset mendukung."
)

# ================= LAMPIRAN =================
doc.add_heading("Lampiran", 1)
for txt in [
    "Kode lengkap: tm-10-Regresi/regresi.py",
    "Dataset: dataset/foods.csv",
    "Grafik analisis: figures/01_histogram_target.png s.d. 06_feature_importance.png",
    "Screenshot terminal: figures/terminal_tahap1.png s.d. terminal_tahap5.png",
    "Script pembuat screenshot: tm-10-Regresi/make_terminal_screenshots.py",
    "Cara menjalankan: python tm-10-Regresi/regresi.py (dari folder root project)",
]:
    doc.add_paragraph(txt, style="List Bullet").paragraph_format.space_after = Pt(2)

doc.save(str(OUT))
print("Tersimpan:", OUT)
