# ============================================================
# make_docx.py — Membangun Laporan_CNN_BrainTumor.docx
# (struktur sama dengan Laporan_CNN_BrainTumor.md)
# Font: Times New Roman 12 pt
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
OUT = BASE / "Laporan_CNN_BrainTumor.docx"

FONT = "Times New Roman"

doc = Document()

# ---------- gaya dasar: Times New Roman 12 pt ----------
style = doc.styles["Normal"]
style.font.name = FONT
style.font.size = Pt(12)
style.paragraph_format.space_after = Pt(6)
style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

for name, size in [("Heading 1", 14), ("Heading 2", 12)]:
    h = doc.styles[name]
    h.font.name = FONT
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = RGBColor.from_string("000000")
    h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    h.element.rPr.rFonts.set(qn("w:ascii"), FONT)
    h.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)


def para(text, bold=False, italic=False, size=None, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def codeblock(text, size=9):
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


def table(rows, header=True, widths=None, size=10):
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
                    r.font.name = FONT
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
    cap = para(caption, italic=True, size=10)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def bullets(items):
    for txt in items:
        p = doc.add_paragraph(txt, style="List Bullet")
        p.paragraph_format.space_after = Pt(2)


def numbers(items):
    # nomor ditulis manual supaya tiap daftar mulai dari 1 (List Number bawaan Word menyambung antar-bagian)
    for i, txt in enumerate(items, 1):
        p = doc.add_paragraph(f"{i}. {txt}")
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.55)
        p.paragraph_format.space_after = Pt(2)


# ================= JUDUL =================
t = doc.add_heading("Klasifikasi Citra MRI Otak dengan CNN Custom (Mini-DenseNet 2D)", 0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
for r in t.runs:
    r.font.name = FONT
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = RGBColor.from_string("000000")

para("Nama : Muhammad Anshari Shidqi          NIM : 434241075", bold=True)
para("Kelas : (isi kelas)   |   Mata Kuliah: Machine Learning — Tugas Klasifikasi Gambar")
para("Metode: CNN from scratch (Keras Functional API, TensorFlow 2.21)   |   Dataset: Brain Tumor MRI (5.600 train + 1.600 test, 4 kelas)")
para("File program: tm-12-cnn-brain-tumor/cnn_brain_tumor.py")
doc.add_paragraph()

# ================= 1. PENDAHULUAN =================
doc.add_heading("1. Pendahuluan", 1)
para(
    "Tugas ini membangun model klasifikasi citra MRI otak dari nol dengan arsitektur "
    "Custom Mini-DenseNet 2D. Berbeda dari pendekatan klasik yang menumpuk "
    "Conv - BatchNorm - MaxPooling lalu Flatten, arsitektur ini memakai koneksi Concat "
    "pada Dense Block sehingga setiap fitur yang diekstrak diteruskan ke seluruh layer "
    "sesudahnya. Pilihan ini menjawab dua kelemahan CNN bertumpuk biasa: informasi yang "
    "hilang karena terus di-pool, dan sinyal gradien yang melemah saat jaringan makin dalam."
)
para(
    "Model dibuat sepenuhnya dari nol tanpa transfer learning, agar bobotnya dapat "
    "dijelaskan dan dievaluasi secara transparan. Ukuran gambar dibatasi 128x128 agar "
    "pelatihan tetap memungkinkan di perangkat tanpa GPU."
)

# ================= 2. DESKRIPSI DATASET =================
doc.add_heading("2. Deskripsi Dataset", 1)
para(
    "Sumber: dataset/archive/ — struktur Training/<kelas> dan Testing/<kelas> dengan 4 "
    "kelas: glioma, meningioma, notumor, dan pituitary."
)
table([
    ["Split", "glioma", "meningioma", "notumor", "pituitary", "Total"],
    ["Training (sumber)", "1.400", "1.400", "1.400", "1.400", "5.600"],
    ["Testing", "400", "400", "400", "400", "1.600"],
], widths=[4.2, 2.2, 2.6, 2.2, 2.4, 2.2])
para(
    "Pembagian 80/20 dilakukan hanya di folder Training. Folder Testing tidak disentuh "
    "sama sekali sampai tahap evaluasi akhir."
)
table([
    ["Subset", "glioma", "meningioma", "notumor", "pituitary", "Total"],
    ["Train (80%)", "1.140", "1.125", "1.100", "1.115", "4.480"],
    ["Validation (20%)", "260", "275", "300", "285", "1.120"],
], widths=[4.2, 2.2, 2.6, 2.2, 2.4, 2.2])
para("Karakteristik data:", bold=True)
bullets([
    "Seimbang sempurna di tingkat folder (1.400 per kelas training, 400 per kelas "
    "testing), sehingga tidak perlu pembobotan kelas.",
    "validation_split bawaan TensorFlow tidak stratified, sehingga jumlah validasi per "
    "kelas berada di rentang 260-300 (bukan rata 280). Dicatat sebagai keterbatasan.",
    "Format .jpg dengan label_mode=\"int\", sehingga loss yang dipakai "
    "sparse_categorical_crossentropy.",
])
figure("01_contoh_gambar.png", 11, "Gambar 1. Sembilan contoh gambar training setelah augmentasi")

# ================= 3. ARSITEKTUR =================
doc.add_heading("3. Arsitektur Model — Custom Mini-DenseNet 2D", 1)
table([
    ["Bagian", "Komposisi", "Output shape"],
    ["Input", "-", "128 x 128 x 3"],
    ["Stem", "Conv2D 32 (3x3, same) - BatchNorm - ReLU", "128 x 128 x 32"],
    ["Dense Block 1", "4 x [BN - ReLU - Conv2D 16 (3x3, same)] - Concat", "128 x 128 x 96"],
    ["Transition 1", "BN - ReLU - Conv2D 48 (1x1) - AveragePooling2D(2)", "64 x 64 x 48"],
    ["Dense Block 2", "4 x [BN - ReLU - Conv2D 16] - Concat", "64 x 64 x 112"],
    ["Transition 2", "BN - ReLU - Conv2D 56 (1x1) - AveragePooling2D(2)", "32 x 32 x 56"],
    ["Dense Block 3", "4 x [BN - ReLU - Conv2D 16] - Concat", "32 x 32 x 120"],
    ["Transition 3", "BN - ReLU - Conv2D 60 (1x1) - AveragePooling2D(2)", "16 x 16 x 60"],
    ["Kepala", "GlobalAveragePooling2D - Dense 128 (ReLU) - Dropout 0.4", "128"],
    ["Output", "Dense 4 (softmax)", "4"],
], widths=[3.2, 8.6, 3.6])
para(
    "Total parameter: 152.232 (149.848 trainable, 2.384 non-trainable berupa statistik "
    "gerak BatchNormalization).",
    bold=True,
)
para("Alasan keputusan desain:", bold=True)
bullets([
    "Concat, bukan Add (beda dari ResNet): fitur tiap layer dikirim utuh ke layer "
    "berikutnya, jadi tidak ada informasi yang terkompresi paksa di setiap blok.",
    "Growth rate 16: tiap layer hanya menambah 16 kanal, sehingga total parameter tetap "
    "kecil dan risiko overfitting rendah untuk 4.480 gambar train.",
    "AveragePooling, bukan MaxPooling: pemadatan rata-rata mempertahankan konteks global, "
    "tidak seperti MaxPooling yang hanya menyimpan nilai ekstrem.",
    "Tanpa MaxPooling sama sekali: seluruh downsampling lewat AveragePooling di Transition "
    "Layer, sehingga resolusi spasial terjaga sampai blok terakhir.",
    "GlobalAveragePooling menggantikan Flatten, sehingga parameter kepala jauh lebih kecil "
    "dan model lebih tahan terhadap pergeseran posisi objek.",
])

# ================= 4. PIPELINE =================
doc.add_heading("4. Data Pipeline dan Metodologi", 1)
table([
    ["Langkah", "Implementasi"],
    ["Resize", "128x128, RGB, batch 32"],
    ["Normalisasi", "Rescaling(1/255) di dalam pipeline data"],
    ["Augmentasi (hanya train)", "RandomFlip(\"horizontal\"), RandomRotation(0.03), RandomZoom(0.1) — tanpa vertical flip"],
    ["Split", "validation_split=0.2, subset=\"training\"/\"validation\", seed=42"],
    ["Performa", "cache() sebelum augmentasi + shuffle(1000) + prefetch(AUTOTUNE)"],
    ["Optimizer", "Adam, learning_rate=1e-3"],
    ["Loss", "sparse_categorical_crossentropy, metrik accuracy"],
    ["Callback", "ReduceLROnPlateau(val_loss, factor=0.5, patience=3), EarlyStopping(patience=7, restore_best_weights=True), ModelCheckpoint(save_best_only)"],
    ["Epoch", "Maksimal 25"],
    ["Seed", "tf.keras.utils.set_random_seed(42) agar reproducible"],
], widths=[4.2, 11])
para("Alat: Python 3.10 - TensorFlow 2.21 (CPU, Windows) - scikit-learn - seaborn/matplotlib.")

# ================= 5. HASIL TRAINING =================
doc.add_heading("5. Hasil Training", 1)
para(
    "Training dihentikan EarlyStopping di epoch 22, dan bobot terbaik diambil dari epoch 15."
)
table([
    ["Epoch", "Train acc", "Val acc", "Val loss", "LR", "Catatan"],
    ["1", "0,6576", "0,2330", "3,0068", "1e-3", "mulai"],
    ["5", "0,7980", "0,5527", "1,1626", "5e-4", "LR sudah turun 1x (epoch 4)"],
    ["10", "0,8440", "0,7670", "0,6352", "5e-4", ""],
    ["15", "0,8609", "0,8402", "0,4347", "5e-4", "val terbaik, model disimpan"],
    ["18", "0,8757", "0,7250", "0,8115", "2,5e-4", "LR turun ke-2"],
    ["22", "0,9123", "0,7875", "0,6483", "1,25e-4", "EarlyStopping"],
], widths=[1.6, 2.5, 2.3, 2.3, 2.2, 4.3])
para(
    "Kurva training menunjukkan pola penting: train accuracy naik stabil sampai 0,9123, "
    "tetapi validation loss berfluktuasi liar (epoch 8 = 4,7769; epoch 14 = 3,0093) padahal "
    "validation accuracy masih bergerak naik. Akibatnya ReduceLROnPlateau memotong learning "
    "rate terlalu dini (epoch 4) saat val_accuracy belum stabil, sehingga model kehilangan "
    "kesempatan konvergensi lebih lanjut."
)
figure("02_kurva_training.png", 15, "Gambar 2. Kurva loss dan accuracy: train vs validation")
para("Waktu total pelatihan: 2 jam 12 menit di CPU (Windows, tanpa GPU).")

# ================= 6. HASIL EVALUASI =================
doc.add_heading("6. Hasil Evaluasi", 1)

doc.add_heading("6.1 Metrik utama (1.600 data testing)", 2)
table([
    ["Metrik", "Nilai"],
    ["Test accuracy", "77,69% (1.243 dari 1.600 benar)"],
    ["Test loss", "0,8478"],
    ["Macro precision", "0,8229"],
    ["Macro recall", "0,7769"],
    ["Macro F1", "0,7696"],
    ["Jumlah prediksi salah", "357"],
], widths=[6, 9])

doc.add_heading("6.2 Classification report", 2)
codeblock("""              precision    recall  f1-score   support

      glioma     0.9897    0.4800    0.6465       400
  meningioma     0.6274    0.8125    0.7081       400
     notumor     0.7392    0.9850    0.8446       400
   pituitary     0.9352    0.8300    0.8795       400

    accuracy                         0.7769      1600
   macro avg     0.8229    0.7769    0.7696      1600
weighted avg     0.8229    0.7769    0.7696      1600""")

doc.add_heading("6.3 Confusion matrix", 2)
table([
    ["Aktual \\ Prediksi", "glioma", "meningioma", "notumor", "pituitary", "Salah"],
    ["glioma", "192", "137", "63", "8", "208"],
    ["meningioma", "2", "325", "58", "15", "75"],
    ["notumor", "0", "6", "394", "0", "6"],
    ["pituitary", "0", "50", "18", "332", "68"],
], widths=[3.4, 2.2, 2.6, 2.2, 2.4, 1.8])
figure("03_confusion_matrix.png", 11, "Gambar 3. Confusion matrix pada data testing")
para("Pembahasan:", bold=True)
bullets([
    "Kesalahan sangat tidak merata: glioma 208, meningioma 75, pituitary 68, dan notumor "
    "hanya 6. Model praktis tidak pernah salah saat menyatakan \"tidak ada tumor\".",
    "Glioma adalah kelas tersulit: recall 0,4800 berarti lebih dari separuh glioma luput. "
    "Namun precision-nya 0,9897 — model sangat yakin saat memprediksi glioma, hanya saja "
    "sering melewatkannya.",
    "Dua pasangan paling tertukar: glioma menjadi meningioma (137 kasus) dan pituitary "
    "menjadi meningioma (50 kasus), konsisten dengan kemiripan tekstur dan lokasi massa "
    "tumor pada MRI.",
    "Gap val accuracy 0,8402 vs test accuracy 0,7769 (6,3 poin) wajar untuk satu kali "
    "split, tetapi menunjukkan generalisasi belum optimal.",
])

# ================= 7. PREDIKSI SALAH =================
doc.add_heading("7. Analisis Prediksi Salah", 1)
figure("04_prediksi_salah.png", 13, "Gambar 4. Sembilan prediksi salah beserta label asli dan prediksi")
para(
    "Dari 357 kesalahan, sembilan contoh pertama yang ditampilkan semuanya glioma "
    "(pengambilan berurutan mengikuti urutan file Testing). Dua pola terlihat jelas:"
)
numbers([
    "Enam dari sembilan contoh bukan tampilan axial (sagittal/koronal). Ini mengisyaratkan "
    "model lebih banyak belajar dari ciri khas tampilan axial — masuk akal karena augmentasi "
    "yang dipakai hanya flip horizontal, rotasi kecil, dan zoom, yang tidak mengajarkan "
    "variasi bidang pemotongan.",
    "Sisanya bergaris tepi tegas atau berbentuk kistik besar, sehingga secara visual "
    "menyerupai lesi perifer (ciri meningioma) atau jaringan normal (ciri notumor) dan model "
    "memilih kelas tetangga.",
])
para(
    "Kesimpulan dari gambar ini: kelemahan utama model terletak pada cakupan variasi citra, "
    "bukan pada arsitekturnya."
)

# ================= 8. KESIMPULAN =================
doc.add_heading("8. Kesimpulan", 1)
numbers([
    "Model Custom Mini-DenseNet 2D (152.232 parameter, dibuat dari nol tanpa pretrained) "
    "berhasil dilatih pada 4.480 gambar dan dievaluasi pada 1.600 gambar testing.",
    "Hasil akhir: test accuracy 77,69%, test loss 0,8478, macro F1 0,7696 — jauh di atas "
    "baseline menebak kelas mayoritas (25%).",
    "Model sangat andal pada kelas notumor (recall 0,9850, hanya 6 kesalahan) dan baik pada "
    "pituitary (f1 0,8795), tetapi lemah pada glioma (recall 0,4800) karena tertukar dengan "
    "meningioma dan notumor.",
    "Penyebab belum optimalnya hasil adalah validation loss yang berfluktuasi liar, yang "
    "memicu penurunan learning rate terlalu awal sehingga bobot terbaik berhenti pada "
    "akurasi validasi 84,02%.",
    "Dibanding literatur klasifikasi tumor otak yang umumnya sekitar 90%, hasil 77,69% "
    "masih di bawah. Namun arsitektur ini terbukti berjalan penuh dari data mentah sampai "
    "model tersimpan, dan kesalahannya dapat dijelaskan secara domain, bukan acak.",
])

# ================= 9. KETERBATASAN =================
doc.add_heading("9. Keterbatasan dan Saran Pengembangan", 1)
para("Keterbatasan", bold=True)
numbers([
    "Resolusi 128x128 menghilangkan detail kecil MRI yang justru penting untuk membedakan "
    "glioma dan meningioma.",
    "Model hanya 152 ribu parameter, kapasitasnya terbatas untuk 4 kelas medis yang tampak "
    "mirip.",
    "validation_split TensorFlow tidak stratified (validasi 260-300 per kelas) dan hanya "
    "satu kali split tanpa cross-validation, sehingga tidak ada ukuran variasi antar-run.",
    "Augmentasi tidak mencakup variasi bidang pemotongan (hanya flip horizontal, rotasi "
    "kecil, zoom), sehingga model kurang tahan terhadap perbedaan orientasi citra.",
    "ReduceLROnPlateau memantau val_loss yang berisik, sehingga learning rate turun terlalu "
    "dini.",
])
para("Saran pengembangan", bold=True)
numbers([
    "Naikkan resolusi ke 224x224 dengan arsitektur yang sama.",
    "Tambahkan label_smoothing=0.1 dan pantau val_accuracy pada ReduceLROnPlateau agar "
    "kalibrasi lebih stabil.",
    "Perbesar kapasitas: growth_rate 16 menjadi 24 dan Dense 128 menjadi 256 (parameter "
    "sekitar 400 ribu).",
    "Tambahkan RandomRotation(0.2) untuk menutup variasi tampilan sagittal/koronal.",
    "Jalankan ulang dengan beberapa seed agar bisa dilaporkan rata-rata + simpangan akurasi.",
])

# ================= 10. LAMPIRAN =================
doc.add_heading("10. Lampiran", 1)
bullets([
    "Program utama: tm-12-cnn-brain-tumor/cnn_brain_tumor.py (jalankan: python cnn_brain_tumor.py)",
    "Versi Google Colab: tm-12-cnn-brain-tumor/cnn_brain_tumor.ipynb (16 cell, dataset diupload sebagai archive.zip)",
    "Gambar hasil: figures/01_contoh_gambar.png, 02_kurva_training.png, 03_confusion_matrix.png, 04_prediksi_salah.png",
    "Model tersimpan: brain_tumor_densenet.keras (2.047 KB) dan best_brain_tumor.keras",
    "Dependensi: Python 3.10, TensorFlow 2.21, scikit-learn, seaborn, matplotlib",
    "Dataset: dataset/archive/Training (5.600 gambar) dan dataset/archive/Testing (1.600 gambar)",
])

doc.save(str(OUT))
print("Tersimpan:", OUT)
