# ============================================================
# make_docx.py — Membangun Laporan_Deep_Learning.docx dari naskah
# (struktur sama dengan Laporan_Deep_Learning.md, narasi dipadatkan)
# ============================================================
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# Agar aman mencetak karakter non-ASCII di konsol Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
OUT = BASE / "Laporan_Deep_Learning.docx"

doc = Document()

# ---------- gaya dasar ----------
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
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
t = doc.add_heading("Klasifikasi Label N dengan Neural Network (Keras Sequential)", 0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER

para("Nama : (isi nama)          NIM : (NIM)", bold=True)
para("Kelas : (isi kelas)   |   Mata Kuliah: Machine Learning — Pertemuan 12: Deep Learning")
para("Metode: Neural Network (Keras Sequential, TensorFlow 2.21)   |   Dataset: BlaBla.xlsx (2.308 × 15)")
para("File program: tm-11-deeplearning/deep_learning.py")
doc.add_paragraph()

# ================= 1. PENDAHULUAN =================
doc.add_heading("1. Pendahuluan", 1)
para(
    "Laporan ini melengkapi program 12 langkah pada modul Pertemuan 12: membangun model "
    "klasifikasi Deep Learning memakai TensorFlow/Keras, dari import library sampai "
    "confusion matrix dan laporan klasifikasi. Dataset BlaBla.xlsx sesuai modul secara "
    "literal: variabel input Umur + B–M, variabel output N (biner 0/1), sehingga aturan "
    "encoding Umur 1–5 dijalankan persis seperti tertera."
)
para(
    "Untuk manipulasi data dipakai polars (bukan pandas murni) — konsisten dengan tugas "
    "sebelumnya dan lebih hemat memori saat memuat Excel."
)

# ================= 2. DESKRIPSI DATASET =================
doc.add_heading("2. Deskripsi Dataset", 1)
para("File: dataset/BlaBla.xlsx — 2.308 baris × 15 kolom.")
table([
    ["Kolom", "Tipe", "Peran"],
    ["A", "Int", "Identifier (5 nilai unik) — di-drop"],
    ["UMUR_TAHUN", "Int", "Fitur → di-encoding jadi kategori 1–5"],
    ["B s/d M", "Int biner 0/1", "Fitur (dipertahankan, termasuk M yang konstan = 1, sesuai modul \"B sampai M\")"],
    ["N", "Int", "Label output — 0 atau 1"],
], widths=[3.5, 3, 8.5])
para(
    "Karakteristik data: label timpang (N=0 ada 1.629 atau 70,6%, N=1 ada 679 atau "
    "29,4%), 1.221 baris duplikat persis, dan 1 nilai kotor UMUR_TAHUN='Y' yang tidak "
    "bisa diparse sebagai angka. Missing value — 0."
)
para(
    "Kolom A di-drop karena hanya penanda baris. Dedupe rentan bermakna hanya jika A "
    "sudah dibuang: baris berisi sama tapi beda nilai A tidak akan terdeteksi duplikat "
    "jika A masih ada. Duplikat dihapus sebelum split agar baris identik tidak muncul "
    "di train dan test sekaligus (data leakage)."
)

# ================= 3. METODOLOGI =================
doc.add_heading("3. Metodologi", 1)
table([
    ["Langkah modul", "Implementasi di deep_learning.py"],
    ["1. Import library", "polars, pandas, numpy, seaborn, matplotlib, sklearn, Keras"],
    ["2. Load dataset", "pl.read_excel(\"dataset/BlaBla.xlsx\")"],
    ["3. Pisahkan fitur & label", "Drop A; X = UMUR_TAHUN, B–M · y = N"],
    ["4. Encoding Umur", "1 = ≤20 · 2 = 21–30 · 3 = 31–40 · 4 = 41–50 · 5 = >50"],
    ["5. Preprocessing", "Buang 1 umur tidak valid → cek missing → deteksi outlier IQR (umur) → hapus 1.221 duplikat"],
    ["6. Split data", "80% latih / 20% uji, random_state=42, stratify=y"],
    ["7. Bangun model", "Sequential: Dense(32, ReLU) → Dense(16, ReLU) → Dense(2, Softmax)"],
    ["8. Compile & train", "adam + sparse_categorical_crossentropy · StandardScaler (fit hanya di train) · 100 epoch, batch 32, validation_split=0.2"],
    ["9. Evaluasi", "model.evaluate di data uji"],
    ["10–11. Confusion matrix", "confusion_matrix + heatmap seaborn"],
    ["12. Laporan klasifikasi", "classification_report (precision/recall/F1)"],
], widths=[5, 10])
para(
    "Alat: Python 3.10, polars 1.43, fastexcel (backend Excel polars), scikit-learn 1.7, "
    "TensorFlow 2.21 (CPU). Script dijalankan dari root project: "
    "python tm-11-deeplearning/deep_learning.py."
)

# ================= 4. SOURCE CODE =================
doc.add_heading("4. Source Code dan Hasil Eksekusi", 1)

# --- langkah 1 ---
doc.add_heading("4.1 Langkah 1 — Import library", 2)
codeblock("""import polars as pl
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense""")
para(
    "sys.stdout.reconfigure(encoding=\"utf-8\") ditambahkan agar output aman di konsol "
    "Windows (cp1252)."
)
figure("terminal_tahap1.png", 12, "Gambar 1. Output terminal langkah 1")

# --- langkah 2 ---
doc.add_heading("4.2 Langkah 2 — Load dataset", 2)
codeblock("""df = pl.read_excel(DATASET_PATH)   # backend fastexcel""")
figure("terminal_tahap2.png", 13, "Gambar 2. Output terminal langkah 2")
para(
    "Dataset terbaca 2.308 × 15. Label N terbaca sebagai string → langsung di-cast ke "
    "Int64 karena hanya berisi \"0\"/\"1\"."
)

# --- langkah 3 ---
doc.add_heading("4.3 Langkah 3 — Pisahkan fitur dan label", 2)
codeblock("""df = df.drop("A").with_columns(pl.col("N").cast(pl.Int64))
fitur_biner = list("BCDEFGHIJKLM")""")
figure("terminal_tahap3.png", 12.5, "Gambar 3. Output terminal langkah 3")
para(
    "Distribusi kelas: N=0 → 1.629 (70,6%), N=1 → 679 (29,4%). Ketimpangan ini menjadi "
    "alasan wajib stratify saat split di langkah 6."
)

# --- langkah 4 ---
doc.add_heading("4.4 Langkah 4 — Encoding Umur (aturan 1–5 modul)", 2)
codeblock("""df = df.with_columns(
    pl.when(pl.col("UMUR_TAHUN") <= 20).then(1)
    .when(pl.col("UMUR_TAHUN") <= 30).then(2)
    .when(pl.col("UMUR_TAHUN") <= 40).then(3)
    .when(pl.col("UMUR_TAHUN") <= 50).then(4)
    .when(pl.col("UMUR_TAHUN") >  50).then(5)
    .otherwise(None)
    .alias("UMUR_KATEGORI")
)""")
figure("terminal_tahap4.png", 12, "Gambar 4. Output terminal langkah 4")
para(
    "Hasil: kategori 1 → 785, 2 → 566, 3 → 451, 4 → 294, 5 → 211. Semua bin terisi, dan "
    "1 umur tidak valid otomatis menjadi null (nilainya 'Y')."
)
figure("02_distribusi_umur.png", 12, "Gambar 5. Distribusi umur hasil encoding 1–5")

# --- langkah 5 ---
doc.add_heading("4.5 Langkah 5 — Preprocessing (missing, outlier, duplikat)", 2)
codeblock("""df = df.drop_nulls(subset=["UMUR_KATEGORI"])   # buang 1 baris 'Y'
df = df.unique(maintain_order=True)            # hapus duplikat
# outlier umur dicek lewat IQR, hanya dideteksi""")
figure("terminal_tahap5.png", 15, "Gambar 6. Output terminal langkah 5")
para(
    "Umur tidak valid: 1 baris dihapus (2.308 → 2.307), missing value kini 0. Outlier "
    "umur via IQR: batas [−16, 72] → 6 outlier, tetap dipertahankan karena umurnya "
    "legitimate secara domain. Duplikat persis: 1.221 baris dihapus (2.307 → 1.086 "
    "data bersih). Fitur biner 0/1 dan kategori umur bersifat diskrit — deteksi "
    "outlier IQR tidak relevan untuk mereka."
)

# --- langkah 6 ---
doc.add_heading("4.6 Langkah 6 — Split data 80/20", 2)
codeblock("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)""")
figure("terminal_tahap6.png", 13.5, "Gambar 7. Output terminal langkah 6")
para(
    "Data akhir 1.086 baris → 868 latih / 218 uji. Proporsi kelas tetap dengan "
    "stratify: uji = {N=0: 99, N=1: 119}."
)
figure("01_distribusi_kelas.png", 11, "Gambar 8. Distribusi label N (timpang 70/30)")

# --- langkah 7 ---
doc.add_heading("4.7 Langkah 7 — Bangun model klasifikasi", 2)
codeblock("""model = Sequential([
    Dense(32, activation="relu", input_shape=(13,)),
    Dense(16, activation="relu"),
    Dense(2,  activation="softmax"),
])""")
figure("terminal_tahap7.png", 13.5, "Gambar 9. Output terminal langkah 7")
para(
    "Total 1.010 parameter (448 + 528 + 34). Dua layer hidden relu menangkap kombinasi "
    "non-linear antara umur dan 12 fitur biner; output 2 unit softmax untuk klasifikasi "
    "2 kelas."
)

# --- langkah 8 ---
doc.add_heading("4.8 Langkah 8 — Compile dan train", 2)
codeblock("""model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit hanya di train
X_test_s  = scaler.transform(X_test)

history = model.fit(X_train_s, y_train, epochs=100,
                    batch_size=32, validation_split=0.2, verbose=2)""")
figure("terminal_tahap8.png", 15.5, "Gambar 10. Output terminal langkah 8 (log 100 epoch diringkas)")
figure("03_training_history.png", 14, "Gambar 11. Kurva training: akurasi & loss per epoch")
para(
    "Akurasi naik dari 52,2% (epoch 1) → 94,96% pada epoch 100. Validation accuracy "
    "stabil di kisaran 88–90% sejak epoch ~5."
)

# --- langkah 9 ---
doc.add_heading("4.9 Langkah 9 — Evaluasi", 2)
codeblock("""loss, acc = model.evaluate(X_test_s, y_test, verbose=0)""")
figure("terminal_tahap9.png", 12, "Gambar 12. Output terminal langkah 9")
para(
    "Test loss 0.3289, test accuracy 92,20% vs train 94,96% — selisih 2,75%, model "
    "tidak overfit dalam arti bermakna."
)

# --- langkah 10-11 ---
doc.add_heading("4.10 Langkah 10–11 — Confusion matrix", 2)
codeblock("""y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred)""")
figure("terminal_tahap10.png", 12, "Gambar 13. Output terminal langkah 10–11")
figure("04_confusion_matrix.png", 11, "Gambar 14. Heatmap confusion matrix pada data uji")
para(
    "Dari 218 data uji: 90 N=0 benar + 111 N=1 benar = 201 benar (92,2%)."
)

# --- langkah 12 ---
doc.add_heading("4.11 Langkah 12 — Laporan klasifikasi", 2)
codeblock("""print(classification_report(y_test, y_pred,
                            target_names=["N=0", "N=1"], digits=4))""")
figure("terminal_tahap11.png", 12, "Gambar 15. Output terminal langkah 12")

# ================= 5. HASIL & PEMBAHASAN =================
doc.add_heading("5. Hasil dan Pembahasan", 1)

doc.add_heading("5.1 Metrik utama (218 data uji)", 2)
table([
    ["Metrik", "Nilai", "Makna"],
    ["Accuracy", "92,20%", "201 dari 218 sampel terklasifikasi benar"],
    ["Loss (testing)", "0.3289", "Konsisten dengan akurasi tinggi"],
    ["Macro F1", "0.9213", "Kedua kelas seimbang performanya"],
    ["Selisih train–test", "2,75 poin", "Tidak ada overfitting berarti"],
], widths=[4, 3, 8])
para(
    "Tanpa model: menebak kelas mayoritas pada data uji (N=1, 119/218) hanya "
    "menghasilkan 54,6%. Lonjakan ~37,6 poin ke 92,2% menunjukkan model mempelajari "
    "pola fitur, bukan sekadar menebak kelas dominan."
)

doc.add_heading("5.2 Confusion matrix", 2)
table([
    ["", "Prediksi N=0", "Prediksi N=1"],
    ["Aktual N=0", "90 (TN)", "9 (FP)"],
    ["Aktual N=1", "8 (FN)", "111 (TP)"],
], widths=[4, 4, 4])
para(
    "- Recall N=1 = 0.9328: dari 119 sampel N=1, hanya 8 yang luput\n"
    "- Recall N=0 = 0.9091: dari 99 sampel N=0, hanya 9 yang salah\n"
    "- False positive (9) dan false negative (8) hampir setara → kesalahan model "
    "tidak condong ke kelas tertentu"
)

doc.add_heading("5.3 Kurva training", 2)
para(
    "Validation accuracy mencapai ~89% cukup cepat (epoch < 10) lalu platô, sementara "
    "validation loss perlahan naik setelah epoch ~40 (0.30 → 0.34). Tanda khas mild "
    "overfitting pada stadium akhir — akurasi test tetap tinggi (92,2%), namun training "
    "sebenarnya bisa dipangkas lebih pendek."
)

doc.add_heading("5.4 Kelebihan dan keterbatasan", 2)
para(
    "Kelebihan: akurasi tinggi di kedua kelas meskipun data timpang; pipeline "
    "preprocessing bersih (duplikat dihapus sebelum split → tanpa data leakage); alur "
    "reproducible (set_seed + random_state=42)."
)
para(
    "Keterbatasan: kolom M konstan (tanpa informasi); hanya 1.086 baris unik untuk 13 "
    "fitur; fitur biner tanpa dokumentasi asalnya sehingga maknanya tidak bisa "
    "diinterpretasikan secara domain."
)

# ================= 6. KESIMPULAN =================
doc.add_heading("6. Kesimpulan", 1)
for txt in [
    "Seluruh 12 langkah modul berjalan penuh pada BlaBla.xlsx: encoding Umur persis "
    "aturan modul (1=≤20 … 5=>50), split 80/20, model Sequential 3 layer, compile & "
    "train 100 epoch.",
    "Preprocessing menghasilkan 1.086 baris bersih: 1 umur tidak valid dibuang, 1.221 "
    "duplikat dihapus (anti data leakage), outlier dideteksi via IQR.",
    "Model 1.010 parameter mencapai accuracy 92,20% dengan macro F1 0.9213 — jauh di "
    "atas baseline menebak kelas mayoritas (54,6%).",
    "Confusion matrix seimbang antarkelas (FP 9, FN 8) dan rentang antar train-test "
    "hanya 2,75 poin → model general dengan baik.",
    "Saran pengembangan: gunakan EarlyStopping (validation loss mulai naik setelah "
    "epoch ~40), atau class_weight untuk mengoreksi ketimpangan 70/30, dan kurangi "
    "epoch jika memakai dataset ini kembali.",
]:
    p = doc.add_paragraph(txt, style="List Number")
    p.paragraph_format.space_after = Pt(2)

# ================= LAMPIRAN =================
doc.add_heading("Lampiran", 1)
for txt in [
    "Program: tm-11-deeplearning/deep_learning.py (run: python tm-11-deeplearning/deep_learning.py)",
    "Grafik: figures/01_distribusi_kelas.png, 02_distribusi_umur.png, 03_training_history.png, 04_confusion_matrix.png",
    "Screenshot terminal per langkah: figures/terminal_tahap1.png s.d. terminal_tahap11.png",
    "Pembuat screenshot: tm-11-deeplearning/make_terminal_screenshots.py (menjalankan program lalu merender output aslinya ke PNG)",
    "Dependensi: Python 3.10, polars 1.43, fastexcel, scikit-learn 1.7, seaborn/matplotlib, TensorFlow 2.21 (pip install tensorflow polars fastexcel)",
]:
    doc.add_paragraph(txt, style="List Bullet").paragraph_format.space_after = Pt(2)

doc.save(str(OUT))
print("Tersimpan:", OUT)
