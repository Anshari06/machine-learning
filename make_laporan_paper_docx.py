# ============================================================
# make_laporan_paper_docx.py — Laporan Analisis Paper Deep Learning
# Font: Times New Roman — body & sub-heading 12 pt, heading 14 pt
# ============================================================
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
OUT = BASE / "Laporan_Analisis_Paper_Deep_Learning.docx"

FONT = "Times New Roman"


def set_style_font(style, size, bold=None, color="000000"):
    style.font.name = FONT
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT)


doc = Document()

# ---------- ukuran halaman (A4, margin 2,5 cm — sama dengan laporan praktikum) ----------
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.5)

# ---------- gaya dasar ----------
set_style_font(doc.styles["Normal"], 12)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)

set_style_font(doc.styles["Title"], 14, bold=True)
set_style_font(doc.styles["Heading 1"], 14, bold=True)
set_style_font(doc.styles["Heading 2"], 12, bold=True)
for s in ("List Bullet", "List Number"):
    set_style_font(doc.styles[s], 12)


def para(text, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if align:
        p.alignment = align
    return p


def table(rows, header=True, widths=None):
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
                    r.font.name = FONT
                    r.font.size = Pt(12)
                    if header and i == 0:
                        r.bold = True
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Cm(w)
    # header berulang antar halaman + baris tidak terpotong di tengah
    tr_pr = t.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def bullets(items):
    for txt in items:
        p = doc.add_paragraph(txt, style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)


def numbered(items):
    """Nomor manual agar setiap daftar mulai dari 1 (List Number bawaan lanjut terus)."""
    for i, txt in enumerate(items, 1):
        p = doc.add_paragraph(f"{i}. {txt}")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.4)
        p.paragraph_format.space_after = Pt(2)


def figure(name, width_cm, caption):
    path = FIG / name
    if not path.exists():
        para(f"[GAMBAR HILANG: {name}]", italic=True)
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = para(caption, italic=True)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ================= COVER (format sama dengan LAPORAN PRAKTIKUM) =================
def cover_line(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14)
    return p


def blank_lines(n):
    for _ in range(n):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)


cover_line("LAPORAN TEORI MACHINE LEARNING")
cover_line("ANALISIS PAPER DEEP LEARNING: CNN DAN LSTM")
blank_lines(4)
doc.add_picture(str(FIG / "logo_unair.png"), width=Cm(9.32))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
blank_lines(5)
cover_line("Muhammad Anshari Shidqi")
cover_line("434241075")
blank_lines(6)
cover_line("FAKULTAS VOKASI")
cover_line("UNIVERSITAS AIRLANGGA")
cover_line("2026")
doc.add_page_break()

# ================= 1. CNN =================
doc.add_heading("1. Analisis Paper Berbasis CNN", 1)
para(
    "Paper pertama yang dianalisis adalah penelitian yang menerapkan algoritma "
    "deep learning berbasis Convolutional Neural Network (CNN) pada citra medis. "
    "Paper ini terbit tahun 2022 sehingga memenuhi syarat paper kurang dari "
    "5 tahun, dan tersedia secara terbuka (open access)."
)

doc.add_heading("Identitas Paper", 2)
para(
    "Performance Analysis of Seven Convolutional Neural Networks (CNNs) with "
    "Transfer Learning for Invasive Ductal Carcinoma (IDC) Grading in Breast "
    "Histopathological Images"
)
bullets([
    "Penulis: Wingates Voon, Yan Chai Hum, Yee Kai Tee, Wun-She Yap, Maheza Irna "
    "Mohamad Salim, Tian Swee Tan, Hamam Mokayed, dan Khin Wee Lai.",
    "Tahun publikasi: 2022 (terbit 10 November 2022; kurang dari 5 tahun).",
    "Jurnal: Scientific Reports. Volume 12, Artikel 19200.",
    "DOI: 10.1038/s41598-022-21848-3.",
    "Sumber: Scientific Reports (akses terbuka) dan PubMed Central (PMC).",
])

doc.add_heading("A. Dataset yang digunakan", 2)
para(
    "Penelitian ini menggunakan dataset Four Breast Cancer Grades (FBCG) — yaitu "
    "dataset empat tingkat kanker payudara — yang dibentuk dari gabungan dua "
    "dataset histopatologi untuk mengklasifikasikan tingkat keganasan kanker "
    "Invasive Ductal Carcinoma (IDC)."
)
bullets([
    "Total dataset: 888 gambar histopatologi.",
    "Asal dataset: gabungan BreaKHis (gambar benign magnifikasi 400X sebagai "
    "Grade 0) dan dataset Breast Cancer Grading (BCG) untuk Grade 1, 2, dan 3.",
    "Jenis data: gambar jaringan payudara berwarna RGB.",
    "Resolusi gambar: 700 × 460 piksel (BreaKHis) dan 1280 × 960 piksel (BCG).",
    "Jumlah kelas: 4 kelas, yaitu Grade 0, Grade 1, Grade 2, dan Grade 3.",
])
para("Contoh citra dari kedua sumber dataset ditunjukkan pada Gambar 1 dan Gambar 2.")
figure(
    "cnn_fig2_breakhis.jpg",
    14,
    "Gambar 1. Contoh citra dataset BreaKHis pada empat magnifikasi: (a) benign dan "
    "(b) malignant. Penelitian ini memakai citra benign magnifikasi 400X sebagai "
    "Grade 0. Sumber: Voon et al. (2022), Gambar 2.",
)
figure(
    "cnn_fig3_bcg_grades.jpg",
    14,
    "Gambar 2. Contoh citra dataset BCG: (a) Grade 1, (b) Grade 2, dan (c) Grade 3. "
    "Sumber: Voon et al. (2022), Gambar 3.",
)
para("Pembagian dataset dilakukan dengan komposisi sebagai berikut.")
table([
    ["Pembagian", "Persentase"],
    ["Training", "80%"],
    ["Testing", "20%"],
], widths=[6, 6])
para(
    "Selain itu, data training menggunakan metode 5-Fold Stratified Cross "
    "Validation untuk menguji kestabilan performa model."
)
para(
    "Peneliti juga menerapkan normalisasi gambar dengan membagi nilai piksel "
    "dengan 255, data augmentation (random flip, rotasi, dan zoom) untuk "
    "mengurangi overfitting pada dataset yang relatif kecil, serta menggunakan "
    "class weighting untuk mengatasi ketidakseimbangan jumlah gambar pada "
    "masing-masing kelas."
)

doc.add_heading("B. Algoritma yang digunakan", 2)
para(
    "Penelitian ini menggunakan algoritma Convolutional Neural Network (CNN) "
    "dengan pendekatan Transfer Learning."
)
para(
    "Peneliti membandingkan tujuh arsitektur CNN yang telah dilatih sebelumnya "
    "(pre-trained models) menggunakan dataset ImageNet, diambil melalui "
    "TensorFlow Hub sebagai feature extractor."
)
table([
    ["No.", "Arsitektur CNN"],
    ["1", "EfficientNetB0"],
    ["2", "EfficientNetV2B0"],
    ["3", "EfficientNetV2B0-21k"],
    ["4", "ResNetV1-50"],
    ["5", "ResNetV2-50"],
    ["6", "MobileNetV1"],
    ["7", "MobileNetV2"],
], widths=[2, 8])
para("Cara kerja algoritma:")
numbered([
    "Gambar histopatologi dimasukkan ke dalam model CNN melalui input layer.",
    "Model CNN yang telah dilatih sebelumnya digunakan untuk mengekstraksi "
    "fitur gambar (feature extraction).",
    "Fitur yang diperoleh diteruskan ke lapisan Dropout (rate 0,5) untuk "
    "mengurangi risiko overfitting.",
    "Lapisan Dense dengan 256 neuron dan aktivasi ReLU digunakan untuk proses "
    "pembelajaran fitur, dilanjutkan Dropout kedua (rate 0,4).",
    "Lapisan Dense terakhir menggunakan empat neuron dengan aktivasi Softmax "
    "untuk menghasilkan klasifikasi empat tingkatan IDC.",
])
para(
    "Dengan pendekatan transfer learning, peneliti dapat memanfaatkan "
    "pengetahuan dari model yang sudah dilatih menggunakan dataset besar "
    "sehingga tidak perlu melatih seluruh arsitektur CNN dari awal."
)

doc.add_heading("C. Evaluasi yang digunakan", 2)
para(
    "Penelitian menggunakan enam metrik untuk mengevaluasi performa ketujuh "
    "model CNN."
)
table([
    ["Metrik", "Fungsi"],
    ["Balanced Accuracy", "Mengukur akurasi dengan mempertimbangkan "
     "ketidakseimbangan kelas."],
    ["Macro Precision", "Mengukur ketepatan prediksi setiap kelas dengan bobot "
     "yang sama."],
    ["Macro Recall", "Mengukur kemampuan model mengenali data dari setiap "
     "kelas."],
    ["Macro F1-Score", "Menggabungkan Macro Precision dan Macro Recall."],
    ["Inference Time", "Mengukur waktu yang dibutuhkan model untuk melakukan "
     "prediksi."],
    ["Training Time", "Mengukur waktu yang dibutuhkan untuk melatih model."],
], widths=[4.5, 11])
para("Hasil evaluasi (5-Fold Cross Validation — model terbaik):")
table([
    ["Metrik", "Hasil Cross Validation"],
    ["Balanced Accuracy", "96,66%"],
    ["Macro Precision", "96,46%"],
    ["Macro Recall", "96,66%"],
    ["Macro F1-Score", "96,42%"],
], widths=[6, 6])
para(
    "Keempat nilai tersebut berasal dari model EfficientNetV2B0-21k yang "
    "memberikan performa terbaik di antara ketujuh model. Pada pengujian "
    "menggunakan data testing, EfficientNetV2B0-21k memperoleh Balanced "
    "Accuracy sebesar 95,24%."
)
para(
    "Sebagai pembanding, rata-rata balanced accuracy ketujuh model adalah "
    "93,61% pada cross-validation dan 93,08% pada data testing, dengan model "
    "terendah EfficientNetV2B0 (90,76% pada cross-validation). Artinya, "
    "selisih antarmodel kecil sehingga semua arsitektur dinilai mampu "
    "mengklasifikasikan tingkat IDC dengan baik."
)
para(
    "Penelitian juga menemukan bahwa MobileNetV1 memiliki waktu inferensi "
    "paling cepat, yaitu sekitar 0,0424 detik per gambar, sedangkan ResNetV2-50 "
    "paling lambat, yaitu sekitar 0,2277 detik."
)
para(
    "Kesimpulan evaluasi: EfficientNetV2B0-21k menjadi model dengan performa "
    "klasifikasi terbaik secara keseluruhan, sedangkan MobileNetV1 menawarkan "
    "keunggulan dalam kecepatan prediksi."
)

doc.add_heading("D. Diskusi dan Keterbatasan", 2)
bullets([
    "Dataset FBCG hanya berisi 888 gambar — termasuk kecil untuk melatih "
    "CNN dari nol, sehingga transfer learning dan data augmentation menjadi "
    "kunci performa penelitian ini.",
    "Penelitian hanya menguji satu dataset (FBCG), sehingga hasilnya belum "
    "tentu berlaku untuk dataset histopatologi lain.",
    "Peneliti tidak melakukan fine-tuning arsitektur pre-trained dan tidak "
    "menerapkan stain normalisasi; keduanya disebut sebagai peluang "
    "pengembangan di masa depan.",
])

# ================= 2. LSTM =================
doc.add_heading("2. Analisis Paper Berbasis LSTM", 1)
para(
    "Paper kedua yang dianalisis adalah penelitian yang menerapkan algoritma "
    "deep learning berbasis Long Short-Term Memory (LSTM) pada data deret waktu "
    "keuangan. Paper ini terbit tahun 2024 sehingga memenuhi syarat paper "
    "kurang dari 5 tahun, dan tersedia dalam versi akses terbuka di arXiv."
)

doc.add_heading("Identitas Paper", 2)
para("A Novel Multivariate Bi-LSTM Model for Short-Term Equity Price Forecasting")
bullets([
    "Penulis: Omkar Oak, Rukmini Nazre, Rujuta Budke, dan Yogita Mahatekar.",
    "Tahun publikasi: 2024 (kurang dari 5 tahun).",
    "Konferensi: 2024 5th IEEE Global Conference for Advancement in Technology "
    "(GCAT).",
    "Penerbit: IEEE.",
    "DOI: 10.1109/GCAT62922.2024.10923989.",
    "ArXiv ID: 2409.14693 (versi akses terbuka).",
    "Sumber: IEEE Xplore (artikel asli) dan arxiv.org (versi akses terbuka).",
])

doc.add_heading("A. Dataset yang digunakan", 2)
para(
    "Penelitian ini menggunakan dataset historis harga saham dari empat "
    "perusahaan yang terdaftar dalam indeks NIFTY 100 di pasar saham India."
)
bullets([
    "ICICI Bank.",
    "NTPC.",
    "Ambuja Cement.",
    "Wipro.",
])
para("Karakteristik dataset:")
bullets([
    "Periode pengambilan data: Januari 2015 hingga Februari 2022 (8 tahun), "
    "diambil dari Yahoo Finance.",
    "Rentang waktu: 8 tahun.",
    "Jenis data: data historis harga saham dengan interval 5 menit yang "
    "dikonversi menjadi data per jam (hourly historical stock data), sehingga "
    "setiap emiten memiliki 10.862 entri.",
    "Variabel utama: Open, High, Low, Close, dan Volume (OHLCV).",
])
para(
    "Peneliti awalnya membuat 50 indikator teknikal menggunakan pustaka TA-Lib, "
    "kemudian memilih 12 fitur yang memiliki korelasi paling tinggi dengan "
    "harga penutupan (greater than 0,99). Dua belas fitur tersebut mencakup "
    "variabel OHLCV dan 7 indikator teknikal:"
)
table([
    ["Indikator", "Keterangan"],
    ["Open, High, Low, Close, Volume", "Variabel harga dan volume perdagangan "
     "(OHLCV)"],
    ["EMA5", "Exponential Moving Average periode 5"],
    ["SMA5", "Simple Moving Average periode 5"],
    ["TRIMA5", "Triangular Moving Average"],
    ["KAMA10", "Kaufman Adaptive Moving Average"],
    ["Lower, Middle, Upper Band", "Bollinger Bands — indikator volatilitas "
     "harga saham"],
], widths=[6, 9.5])
figure(
    "lstm_fig2_icici_data.png",
    12,
    "Gambar 3. Statistik deskriptif dataset ICICI Bank (10.862 entri per jam) untuk "
    "12 fitur yang dipakai model. Sumber: Oak et al. (2024), Gambar 2.",
)
para(
    "Peneliti melakukan normalisasi menggunakan metode Min-Max Scaling dengan "
    "rentang nilai 0 sampai 1."
)
para("Pembagian dataset dilakukan dengan komposisi sebagai berikut.")
table([
    ["Pembagian", "Persentase", "Jumlah Data"],
    ["Training", "70%", "7.586"],
    ["Testing", "15%", "1.626"],
    ["Validation", "15%", "1.626"],
], widths=[5, 4, 4])
para(
    "Data kemudian dibentuk menjadi urutan menggunakan metode sliding window "
    "dengan panjang 24 jam untuk memprediksi harga penutupan saham pada satu "
    "jam berikutnya."
)
figure(
    "lstm_fig7_ambujacem.png",
    14,
    "Gambar 4. Contoh deret waktu harga penutupan saham Ambuja Cement pada data uji "
    "(garis oranye) beserta hasil prediksi keenam konfigurasi model (garis biru). "
    "Sumber: Oak et al. (2024), Gambar 7.",
)

doc.add_heading("B. Algoritma yang digunakan", 2)
para(
    "Penelitian ini menggunakan algoritma Bidirectional Long Short-Term Memory "
    "(Bi-LSTM) dengan pendekatan multivariate."
)
para(
    "Bi-LSTM merupakan pengembangan dari LSTM yang memiliki dua arah "
    "pemrosesan informasi, yaitu forward dan backward. Dengan demikian, model "
    "dapat mempelajari pola urutan data melalui dua arah dalam satu jendela "
    "input."
)
para(
    "Pendekatan multivariate memungkinkan model memanfaatkan beberapa variabel "
    "sekaligus, bukan hanya satu variabel harga penutupan saham."
)
para("Penelitian membandingkan enam konfigurasi model:")
table([
    ["No.", "Model", "Input"],
    ["1", "Univariate LSTM", "Close"],
    ["2", "Univariate Bi-LSTM", "Close"],
    ["3", "Multivariate LSTM", "OHLCV"],
    ["4", "Multivariate Bi-LSTM", "OHLCV"],
    ["5", "Multivariate LSTM + Technical Indicators", "OHLCV dan indikator "
     "teknikal"],
    ["6", "Multivariate Bi-LSTM + Technical Indicators", "OHLCV dan indikator "
     "teknikal"],
], widths=[1.2, 8.3, 6])
para("Model keenam merupakan model utama yang diusulkan dalam penelitian tersebut.")
para("Cara kerja algoritma:")
numbered([
    "Data historis harga saham dan indikator teknikal dikumpulkan.",
    "Data dinormalisasi menggunakan Min-Max Scaling.",
    "Data dibentuk menjadi urutan 24 jam menggunakan sliding window.",
    "Urutan data diproses menggunakan arsitektur Bi-LSTM.",
    "Model mempelajari pola perubahan harga saham melalui dua arah "
    "pemrosesan (forward dan backward).",
    "Model menghasilkan prediksi harga penutupan saham untuk satu jam "
    "berikutnya.",
])
para("Pengaturan pelatihan model:")
bullets([
    "Optimizer: Adam (learning rate 0,001).",
    "Loss Function: Mean Squared Error (MSE).",
    "Epoch: 10.",
    "Early Stopping: patience 5.",
    "Hardware: Google Colab T4 GPU.",
])

doc.add_heading("C. Evaluasi yang digunakan", 2)
para(
    "Penelitian menggunakan lima metrik evaluasi untuk mengukur kemampuan "
    "model dalam memprediksi harga saham."
)
table([
    ["Metrik", "Fungsi"],
    ["R-Squared (R²)", "Mengukur seberapa baik model menjelaskan variasi data "
     "aktual."],
    ["RMSE", "Mengukur akar rata-rata kuadrat kesalahan prediksi."],
    ["MSE", "Mengukur rata-rata kuadrat kesalahan prediksi."],
    ["MAE", "Mengukur rata-rata selisih absolut antara prediksi dan nilai "
     "aktual."],
    ["MAPE", "Mengukur rata-rata kesalahan prediksi dalam bentuk persentase."],
], widths=[3.5, 12])
para("Hasil evaluasi — rata-rata pengujian pada empat perusahaan:")
table([
    ["Metrik", "Hasil"],
    ["R²", "99,4779%"],
    ["RMSE", "0,0103955"],
    ["MSE", "tidak dilaporkan terpisah (MSE = RMSE², sehingga sekitar 0,00011)"],
    ["MAE", "0,007485"],
    ["MAPE", "1,1635%"],
], widths=[4, 11.5])
para(
    "Catatan: paper melaporkan nilai MSE sebagai loss function, tetapi tabel "
    "hasil hanya memuat RMSE, R², MAE, dan MAPE. Karena RMSE adalah akar "
    "kuadrat dari MSE, nilai MSE rata-rata dapat diturunkan dari RMSE tersebut."
)
para(
    "Model Multivariate Bi-LSTM dengan indikator teknikal menghasilkan "
    "performa terbaik dibandingkan konfigurasi model lainnya, dengan nilai R² "
    "tertinggi 99,6736% pada Ambuja Cement dan 99,61% pada Wipro."
)
para(
    "Penelitian juga menemukan bahwa model Multivariate Bi-LSTM dengan "
    "indikator teknikal menghasilkan peningkatan R² sebesar 3,9833% dibandingkan "
    "model Multivariate LSTM tanpa indikator teknikal."
)
para(
    "Kesimpulan evaluasi: penggunaan Bi-LSTM dengan pendekatan multivariate "
    "dan indikator teknikal mampu memberikan hasil prediksi harga saham yang "
    "lebih baik dibandingkan konfigurasi model pembanding dalam eksperimen "
    "penelitian tersebut."
)

doc.add_heading("D. Diskusi dan Keterbatasan", 2)
bullets([
    "Angka R² 99,4779% adalah koefisien determinasi pada eksperimen backtest "
    "menggunakan data historis — bukan berarti model pasti memiliki akurasi "
    "99,47% dalam penggunaan nyata di pasar saham.",
    "Kedua belas fitur terpilih justru karena berkorelasi sangat tinggi "
    "(> 0,99) dengan harga penutupan. Sebagian fitur (moving average, "
    "Bollinger Band) diturunkan langsung dari harga penutupan, sehingga ada "
    "potensi kebocoran informasi (data leakage) yang membuat angka hasil "
    "terlihat sangat tinggi.",
    "Hasil yang sangat tinggi tidak otomatis menjamin performa pada data saham "
    "masa depan; pengujian pada data periode berikutnya diperlukan untuk "
    "memastikan generalisasi model.",
    "Penelitian hanya menggunakan empat emiten di satu bursa (NSE India) "
    "pada satu periode, sehingga cakupan datanya terbatas.",
])

# ================= 3. PERBANDINGAN =================
doc.add_heading("3. Perbandingan Kedua Paper", 1)
para(
    "Setelah menganalisis masing-masing paper, berikut perbandingan berdasarkan "
    "tiga aspek utama yang diminta dalam tugas."
)
table([
    ["Aspek", "CNN", "LSTM"],
    ["Judul penelitian", "IDC Grading pada gambar histopatologi payudara",
     "Short-Term Equity Price Forecasting"],
    ["Tahun", "2022", "2024"],
    ["Algoritma", "CNN + Transfer Learning", "Multivariate Bi-LSTM"],
    ["Dataset", "Gambar histopatologi (dataset FBCG)",
     "Data historis harga saham per jam"],
    ["Jumlah data", "888 gambar", "4 emiten, 10.862 entri per emiten"],
    ["Jenis permasalahan", "Klasifikasi", "Regresi / forecasting"],
    ["Model utama", "EfficientNetV2B0-21k",
     "Multivariate Bi-LSTM + indikator teknikal"],
    ["Evaluasi utama", "Balanced Accuracy, Precision, Recall, F1",
     "R², RMSE, MSE, MAE, MAPE"],
    ["Hasil terbaik", "Balanced Accuracy 96,66% (CV), 95,24% (testing)",
     "R² 99,4779%, MAPE 1,1635%"],
], widths=[3.5, 6, 6])

# ================= 4. KESIMPULAN =================
doc.add_heading("4. Kesimpulan", 1)
para(
    "Berdasarkan kedua penelitian tersebut, dapat disimpulkan bahwa CNN dan "
    "LSTM memiliki karakteristik serta penerapan yang berbeda dalam "
    "menyelesaikan permasalahan menggunakan deep learning."
)
para(
    "Pada penelitian pertama, CNN digunakan untuk melakukan klasifikasi tingkat "
    "kanker payudara berdasarkan gambar histopatologi. Penggunaan transfer "
    "learning memungkinkan model memanfaatkan fitur yang telah dipelajari "
    "sebelumnya untuk meningkatkan performa klasifikasi, khususnya ketika "
    "jumlah dataset relatif terbatas."
)
para(
    "Sementara itu, penelitian kedua menggunakan Bi-LSTM untuk melakukan "
    "prediksi harga saham berdasarkan data historis dan indikator teknikal. "
    "Penggunaan pendekatan multivariate memungkinkan model mempelajari hubungan "
    "berbagai variabel yang memengaruhi perubahan harga saham."
)
para(
    "Dengan demikian, CNN lebih sesuai digunakan untuk mempelajari pola dan "
    "karakteristik data berbentuk gambar, sedangkan LSTM lebih sesuai untuk "
    "mempelajari pola hubungan data berurutan, seperti data historis harga "
    "saham. Pemilihan metrik evaluasi pun menyesuaikan jenis permasalahan: "
    "metrik klasifikasi (balanced accuracy, precision, recall, F1) untuk CNN "
    "dan metrik regresi (R², RMSE, MAE, MAPE) untuk LSTM."
)

# ================= 5. REFERENSI =================
doc.add_heading("5. Referensi", 1)
para("[1] CNN", bold=True)
para(
    "Voon, W., Hum, Y. C., Tee, Y. K., Yap, W. S., Salim, M. I. M., Tan, T. S., "
    "Mokayed, H., & Lai, K. W. (2022). Performance analysis of seven "
    "Convolutional Neural Networks (CNNs) with transfer learning for Invasive "
    "Ductal Carcinoma (IDC) grading in breast histopathological images. "
    "Scientific Reports, 12, 19200. https://doi.org/10.1038/s41598-022-21848-3",
    align=WD_ALIGN_PARAGRAPH.LEFT,
)
para("[2] LSTM", bold=True)
para(
    "Oak, O., Nazre, R., Budke, R., & Mahatekar, Y. (2024). A novel multivariate "
    "Bi-LSTM model for short-term equity price forecasting. In 2024 5th IEEE "
    "Global Conference for Advancement in Technology (GCAT). IEEE. "
    "https://doi.org/10.1109/GCAT62922.2024.10923989",
    align=WD_ALIGN_PARAGRAPH.LEFT,
)

doc.save(str(OUT))
print("Tersimpan:", OUT)
