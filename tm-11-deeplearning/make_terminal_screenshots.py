# ============================================================
# make_terminal_screenshots.py
# Menjalankan deep_learning.py, menangkap seluruh output
# terminal, lalu me-render-nya menjadi screenshot PNG bergaya
# terminal (background gelap, font monospace) per langkah.
#
# Hasil: tm-11-deeplearning/figures/terminal_tahapN.png
# ============================================================

import os
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPT = BASE_DIR / "tm-11-deeplearning" / "deep_learning.py"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# --- 1. Jalankan deep_learning.py dan tangkap output (stdout) ---
env = os.environ.copy()
env["COLUMNS"] = "120"  # polars membungkus tabel sesuai lebar ini
proc = subprocess.run(
    [sys.executable, str(SCRIPT)],
    cwd=str(BASE_DIR),
    capture_output=True,
    env=env,
)
if proc.returncode != 0:
    print("deep_learning.py gagal dijalankan!")
    print(proc.stderr.decode("utf-8", errors="replace"))
    sys.exit(1)

text = proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
print(f"Output tertangkap: {len(text.splitlines())} baris")

# --- 2. Pecah output per langkah: header '====' + 'n. JUDUL' ---
#        (langkah modul ditulis "1. IMPORT LIBRARY", dst.)
sections = [b for b in re.split(r"(?m)^(?=={60}\n\d+(?:-\d+)?\. )", text) if b.strip()]
print(f"Terpecah menjadi {len(sections)} bagian (langkah).")

# --- 3. Lipat log epoch pada langkah 8 (100 epoch terlalu panjang
#        untuk satu screenshot); teks dipangkas dengan penanda ---
def ringkas_epoch(lines):
    # Tiap epoch terdiri dari 2 baris: 'Epoch n/100' + baris metrik.
    # Pertahankan 2 epoch pertama + 1 epoch terakhir, sisanya digantikan
    # penanda. Blok di luar log epoch (compile, scaler, dsb.) utuh.
    idx = [i for i, ln in enumerate(lines) if re.fullmatch(r"Epoch \d+/100", ln)]
    if len(idx) <= 5:
        return lines
    return (
        lines[: idx[2]]                                          # 2 epoch pertama
        + ["    ... (97 epoch terlipat, pola serupa) ..."]
        + lines[idx[-1] :]                                       # epoch terakhir
    )


processed = []
for section in sections:
    lines = section.rstrip("\n").split("\n")
    if any("COMPILE DAN TRAIN" in ln for ln in lines[:3]):
        lines = ringkas_epoch(lines)
    processed.append("\n".join(lines))
sections = processed

# --- 4. Pilih font monospace (utama: Consolas, cadangan: DejaVu) ---
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    os.path.join(sys.prefix, "Lib", "site-packages", "matplotlib", "mpl-data", "fonts", "ttf", "DejaVuSansMono.ttf"),
]


def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


# --- 5. Render tiap bagian menjadi PNG bergaya terminal ---
BG = (12, 12, 12)         # background terminal
FG = (204, 204, 204)      # teks utama
BAR = (32, 32, 32)        # title bar
GRAY = (150, 150, 150)    # teks title bar
DOTS = [(232, 17, 35), (255, 195, 0), (40, 180, 80)]  # merah, kuning, hijau

for idx, section in enumerate(sections, start=1):
    lines = section.rstrip("\n").split("\n")
    if not any(re.match(r"^\d+(-\d+)?\. ", ln) for ln in lines[:3]):
        continue  # lewati potongan yang bukan header langkah

    # ukuran font disesuaikan agar lebar gambar tidak melebihi ~1750 px
    font_size, font = 16, load_font(16)
    while font_size > 11:
        max_w = max(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(ln, font=font) for ln in lines)
        if max_w + 40 <= 1750:
            break
        font_size -= 1
        font = load_font(font_size)

    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    widths = [draw.textlength(ln, font=font) for ln in lines]
    text_w = int(max(widths)) if widths else 0
    line_h = int(font_size * 1.45)
    pad = 16
    title_h = 34

    img_w = max(text_w + pad * 2, 420)
    img_h = title_h + pad * 2 + line_h * len(lines)

    img = Image.new("RGB", (img_w, img_h), BG)
    d = ImageDraw.Draw(img)

    # title bar + tiga titik jendela
    d.rectangle([0, 0, img_w, title_h], fill=BAR)
    for i, color in enumerate(DOTS):
        x, y = 16 + i * 22, title_h // 2
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=color)
    d.text((92, title_h // 2), "python tm-11-deeplearning/deep_learning.py", font=font, fill=GRAY, anchor="lm")

    # teks output
    y = title_h + pad
    for ln in lines:
        d.text((pad, y), ln, font=font, fill=FG)
        y += line_h

    out = FIG_DIR / f"terminal_tahap{idx}.png"
    img.save(out)
    print(f"Tersimpan: {out}  ({img_w}x{img_h}px, font {font_size}px, {len(lines)} baris)")

print("Selesai render screenshot terminal.")
