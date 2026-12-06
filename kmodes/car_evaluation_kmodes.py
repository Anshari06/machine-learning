"""
K-Modes (implementasi manual) pada dataset Car Evaluation — UCI ML Repository id=19.

Meniru langkah pada dataset/Contoh Soal K-Modes.xlsx:
    data -> centroid awal -> tabel dissimilarity per iterasi -> mode baru
    -> ulangi sampai keanggotaan stabil -> kesimpulan.

Output yang dihasilkan di folder ini:
    - hasil_kmodes_car_evaluation.xlsx  (sheet "Elbow" + sheet "K-Modes")
    - car_evaluation.csv                (dataset penuh 1728 baris)
    - sample_30.csv                     (sampel 30 baris yang dipakai)

Jalankan:  python kmodes/car_evaluation_kmodes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from ucimlrepo import fetch_ucirepo

# ---------------------------------------------------------------- parameter
BASE_DIR = Path(__file__).resolve().parent
SEED = 42            # seed sampling & inisialisasi supaya hasil reproducible
JUMLAH_SAMPEL = 30   # jumlah objek yang ditampilkan langkah demi langkah
K_MAKS = 10          # rentang K pada kurva elbow (K = 1..10)
N_INIT = 5           # percobaan inisialisasi acak tiap K, diambil error terkecil
MAX_ITER = 30        # pengaman iterasi maksimum
AMBANG_PENURUNAN = 10.0  # persen: K optimal = K pertama yang penurunannya < 10%

FITUR = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
TARGET = "class"


# ================================================================ langkah K-Modes
def dissimilarity(objek, mode) -> int:
    """Jarak dissimilarity sederhana: jumlah atribut yang tidak cocok."""
    return sum(1 for a, b in zip(objek, mode) if a != b)


def tentukan_cluster(X: np.ndarray, modes: list) -> tuple[np.ndarray, np.ndarray]:
    """Hitung jarak tiap objek ke tiap centroid lalu ambil argmin (seri -> cluster pertama)."""
    n, k = len(X), len(modes)
    jarak = np.empty((n, k), dtype=int)
    for j, mode in enumerate(modes):
        for i, objek in enumerate(X):
            jarak[i, j] = dissimilarity(objek, mode)
    labels = jarak.argmin(axis=1)
    return labels, jarak


def mode_kolom(nilai) -> str:
    """Modus satu fitur; kalau seri diambil nilai yang muncul pertama (deterministik)."""
    frek: dict = {}
    for v in nilai:
        frek[v] = frek.get(v, 0) + 1
    terbaik = max(frek.values())
    for v in nilai:  # urutan anggota cluster dipakai buat memutus seri
        if frek[v] == terbaik:
            return v


def update_modes(X: np.ndarray, labels: np.ndarray, modes_lama: list) -> list:
    """Mode baru tiap cluster (per kolom). Cluster kosong memakai mode lama."""
    modes_baru = []
    for c in range(len(modes_lama)):
        anggota = X[labels == c]
        if len(anggota) == 0:
            modes_baru.append(list(modes_lama[c]))
        else:
            modes_baru.append([mode_kolom(anggota[:, j]) for j in range(X.shape[1])])
    return modes_baru


def jalankan_kmodes(X: np.ndarray, modes_awal: list) -> tuple[list, bool]:
    """Loop K-Modes sampai mode tidak berubah (konvergen). Mengembalikan riwayat iterasi."""
    modes = [list(m) for m in modes_awal]
    riwayat = []
    for it in range(1, MAX_ITER + 1):
        labels, jarak = tentukan_cluster(X, modes)
        error = int(jarak[np.arange(len(X)), labels].sum())
        modes_baru = update_modes(X, labels, modes)
        riwayat.append(
            {
                "iterasi": it,
                "mode_dipakai": [m[:] for m in modes],
                "labels": labels.copy(),
                "jarak": jarak.copy(),
                "mode_baru": [m[:] for m in modes_baru],
                "error": error,
            }
        )
        if modes_baru == modes:  # keanggotaan & mode stabil -> berhenti
            return riwayat, True
        modes = modes_baru
    return riwayat, False


def kmodes_terbaik(X: np.ndarray, k: int, seed: int = SEED) -> dict:
    """Jalankan K-Modes sebanyak N_INIT inisialisasi acak, kembalikan hasil error terkecil."""
    if k == 1:
        modes_awal = [[mode_kolom(X[:, j]) for j in range(X.shape[1])]]
        riwayat, ok = jalankan_kmodes(X, modes_awal)
        return {"error": riwayat[-1]["error"], "riwayat": riwayat, "konvergen": ok,
                "modes_awal": modes_awal, "id_awal": ["V1"]}

    kandidat = []
    for i in range(N_INIT):
        rng = np.random.default_rng([seed, k, i])
        idx = rng.choice(len(X), size=k, replace=False)
        modes_awal = [list(X[t]) for t in idx]
        riwayat, ok = jalankan_kmodes(X, modes_awal)
        kandidat.append(
            {
                "error": riwayat[-1]["error"],
                "riwayat": riwayat,
                "konvergen": ok,
                "modes_awal": modes_awal,
                "id_awal": [f"V{t + 1}" for t in idx],
            }
        )
    return min(kandidat, key=lambda r: r["error"])


# ================================================================ elbow
def tabel_elbow(X: np.ndarray) -> pd.DataFrame:
    baris = []
    error_sebelumnya = None
    for k in range(1, K_MAKS + 1):
        error = kmodes_terbaik(X, k)["error"]
        if error_sebelumnya in (None, 0):
            penurunan = np.nan
        else:
            penurunan = (error_sebelumnya - error) / error_sebelumnya * 100
        baris.append({"K": k, "Total Error": error, "Penurunan Error (%)": penurunan})
        error_sebelumnya = error
    return pd.DataFrame(baris)


def pilih_k(df: pd.DataFrame) -> tuple[int, float]:
    """K optimal = K pertama yang penurunan error-nya di bawah ambang 10%."""
    for _, r in df.iterrows():
        p = r["Penurunan Error (%)"]
        if pd.notna(p) and p < AMBANG_PENURUNAN:
            return int(r["K"]), float(p)
    # fallback: tidak ada yang < 10% -> pakai K dengan lonjakan penurunan terbesar
    isi = df.dropna(subset=["Penurunan Error (%)"])
    idx = isi["Penurunan Error (%)"].idxmax()
    return int(isi.loc[idx, "K"]), float(isi.loc[idx, "Penurunan Error (%)"])


# ================================================================ utilitas tabel
def id_objek(n: int) -> list[str]:
    return [f"V{i + 1}" for i in range(n)]


def daftar_id_anggota(labels: np.ndarray, cluster: int) -> list[str]:
    return [f"V{i + 1}" for i, l in enumerate(labels) if l == cluster]


# ================================================================ tulis Excel
THIN = Side(style="thin", color="808080")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
FILL_JUDUL = PatternFill("solid", fgColor="D9E1F2")
FILL_KOP = PatternFill("solid", fgColor="FCE4D6")
FILL_K_OPT = PatternFill("solid", fgColor="C6EFCE")
FILL_KONVERGEN = PatternFill("solid", fgColor="E2EFDA")


def tulis_judul(ws, baris: int, teks: str, ukuran: int = 14) -> int:
    c = ws.cell(row=baris, column=1, value=teks)
    c.font = Font(bold=True, size=ukuran)
    return baris + 1


def tulis_section(ws, baris: int, teks: str) -> int:
    c = ws.cell(row=baris, column=1, value=teks)
    c.font = Font(bold=True, size=12)
    c.fill = FILL_JUDUL
    for col in range(2, 12):
        ws.cell(row=baris, column=col).fill = FILL_JUDUL
    return baris + 1


def tulis_catatan(ws, baris: int, teks: str) -> int:
    ws.cell(row=baris, column=1, value=teks).font = Font(italic=True, size=10)
    return baris + 1


def tulis_tabel(ws, baris: int, headers: list, rows: list, highlight: set[int] | None = None) -> int:
    """Tulis tabel berbingkai. `highlight` = set nomor baris data (1-based) yang diwarnai."""
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=baris, column=j, value=h)
        c.font = Font(bold=True)
        c.fill = FILL_KOP
        c.border = BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, data in enumerate(rows, start=1):
        for j, v in enumerate(data, start=1):
            c = ws.cell(row=baris + i, column=j, value=v)
            c.border = BORDER
            if highlight and i in highlight:
                c.fill = FILL_K_OPT
    return baris + len(rows) + 1


def atur_lebar_kolom(ws):
    for kol in ws.iter_cols():
        lebar = 0
        for c in kol:
            if c.value is not None:
                lebar = max(lebar, max(len(s) for s in str(c.value).split("\n")))
        ws.column_dimensions[kol[0].column_letter].width = min(max(lebar + 3, 9), 46)


def sheet_elbow(wb: Workbook, df: pd.DataFrame, k_opt: int, penurunan_k: float, n_rows: int) -> None:
    ws = wb.create_sheet("Elbow")
    baris = tulis_judul(ws, 1, "Elbow Method — Menentukan Jumlah Cluster (K)")
    baris = tulis_catatan(
        ws, baris,
        f"Dataset: Car Evaluation (UCI ML Repository id=19), sampel {n_rows} objek "
        f"(random_state={SEED}).",
    )
    baris = tulis_catatan(
        ws, baris,
        f"Tiap K dijalankan {N_INIT}x inisialisasi acak (seed tetap), diambil total "
        "dissimilarity error terkecil, lalu dihitung penurunan error antar K berturut-turut.",
    )
    baris = tulis_catatan(
        ws, baris,
        f"K optimal = K pertama dengan penurunan error < {AMBANG_PENURUNAN:.0f}%.",
    )
    baris += 1

    baris = tulis_section(ws, baris, "Tabel Total Error tiap K")
    kop_baris = baris
    rows = []
    for _, r in df.iterrows():
        p = r["Penurunan Error (%)"]
        ket = ""
        if int(r["K"]) == k_opt:
            ket = f"K OPTIMAL (penurunan {p:.2f}% < {AMBANG_PENURUNAN:.0f}%)"
        rows.append(
            [
                int(r["K"]),
                int(r["Total Error"]),
                round(float(p), 2) if pd.notna(p) else "-",
                ket,
            ]
        )
    highlight = {i for i, r in enumerate(rows, start=1) if r[0] == k_opt}
    baris = tulis_tabel(
        ws,
        baris,
        ["K", "Total Dissimilarity Error", "Penurunan Error (%)", "Keterangan"],
        rows,
        highlight=highlight,
    )
    baris += 1

    baris = tulis_section(ws, baris, "Kesimpulan Penentuan K")
    baris = tulis_catatan(
        ws, baris,
        f"Penurunan error dari K={k_opt - 1} ke K={k_opt} sebesar {penurunan_k:.2f}% "
        f"pertama kali berada di bawah ambang {AMBANG_PENURUNAN:.0f}%, sehingga jumlah "
        f"cluster optimal yang dipakai adalah K={k_opt}.",
    )

    chart = LineChart()
    chart.title = "Elbow Method — Total Dissimilarity Error"
    chart.style = 12
    chart.y_axis.title = "Total Error"
    chart.x_axis.title = "K"
    data = Reference(ws, min_col=2, min_row=kop_baris, max_row=kop_baris + len(rows))
    cats = Reference(ws, min_col=1, min_row=kop_baris + 1, max_row=kop_baris + len(rows))
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.height, chart.width = 9, 16
    ws.add_chart(chart, f"A{baris + 2}")

    atur_lebar_kolom(ws)


def sheet_kmodes(
    wb: Workbook,
    df_sampel: pd.DataFrame,
    k: int,
    hasil: dict,
    penurunan_k: float,
) -> None:
    ws = wb.create_sheet("K-Modes")
    fitur = FITUR
    n = len(df_sampel)
    riwayat = hasil["riwayat"]

    baris = tulis_judul(ws, 1, "Soal K-Modes")
    baris = tulis_catatan(
        ws, baris,
        "Dataset: Car Evaluation (UCI ML Repository id=19) — 1728 objek, 6 fitur "
        f"kategorikal ({', '.join(fitur)}) + target {TARGET}.",
    )
    baris = tulis_catatan(
        ws, baris,
        f"Diambil sampel {n} objek secara acak (random_state={SEED}) lalu dikerjakan "
        "langkah demi langkah seperti contoh soal.",
    )
    baris += 1

    # ---- tabel data
    baris = tulis_section(ws, baris, "Data")
    rows = [
        [f"V{i + 1}"] + [df_sampel.iloc[i][c] for c in fitur] for i in range(n)
    ]
    baris = tulis_tabel(ws, baris, ["ID"] + fitur, rows)
    baris += 1

    # ---- centroid awal
    baris = tulis_section(ws, baris, f"K = {k}, kita bagi jadi {k} Cluster")
    baris = tulis_catatan(
        ws, baris,
        "Centroid awal dipilih acak dari data (seed tetap) sebagai inisialisasi.",
    )
    rows = []
    for c, idc in enumerate(hasil["id_awal"]):
        rows.append([f"C{c + 1}", idc] + list(hasil["modes_awal"][c]))
    baris = tulis_tabel(ws, baris, ["Cluster", "Centroid awal"] + fitur, rows)
    baris += 1

    # ---- iterasi
    for r in riwayat:
        it = r["iterasi"]
        baris = tulis_section(ws, baris, f"Menghitung Cluster (Iterasi {it})")
        rows = []
        for i in range(n):
            label = int(r["labels"][i]) + 1
            rows.append(
                [f"V{i + 1}"]
                + [df_sampel.iloc[i][c] for c in fitur]
                + [int(x) for x in r["jarak"][i]]
                + [label]
            )
        baris = tulis_tabel(
            ws, baris, ["ID"] + fitur + [f"C{j + 1}" for j in range(k)] + ["Cluster"], rows
        )
        baris = tulis_catatan(
            ws, baris,
            f"Total dissimilarity error iterasi {it}: {r['error']}",
        )
        baris += 1

        baris = tulis_section(ws, baris, f"Mode Baru (Iterasi {it})")
        rows = []
        for c in range(k):
            anggota = daftar_id_anggota(r["labels"], c)
            rows.append([f"C{c + 1}", ", ".join(anggota) if anggota else "(kosong)"]
                        + list(r["mode_baru"][c]))
        baris = tulis_tabel(ws, baris, ["Cluster", "Centroid baru"] + fitur, rows)

        if r is riwayat[-1]:
            if hasil["konvergen"]:
                baris = tulis_catatan(
                    ws, baris,
                    f"Mode pada iterasi {it} sama dengan mode sebelumnya dan tidak ada "
                    "perubahan penempatan objek -> algoritma BERHENTI (konvergen).",
                )
                for col in range(1, 3 + len(fitur)):
                    ws.cell(row=baris - 1, column=col).fill = FILL_KONVERGEN
            else:
                baris = tulis_catatan(
                    ws, baris,
                    f"Belum konvergen setelah {MAX_ITER} iterasi (dihentikan sebagai pengaman).",
                )
        baris += 1

    # ---- kesimpulan
    baris = tulis_section(ws, baris, "Kesimpulan K-Modes")
    p1 = (
        f"Berdasarkan pengelompokan {n} objek menggunakan algoritma K-Modes dengan "
        f"jumlah cluster (K={k}), diperoleh {k} kelompok kendaraan berdasarkan kemiripan "
        f"{', '.join(fitur)}."
    )
    baris = tulis_catatan(ws, baris, p1)
    ws.cell(row=baris - 1, column=1).font = Font(size=11)
    for c in range(k):
        anggota = daftar_id_anggota(riwayat[-1]["labels"], c)
        mode = ", ".join(riwayat[-1]["mode_baru"][c])
        paragraf = (
            f"Cluster {c + 1} terdiri atas "
            f"{', '.join(anggota) if anggota else '(tidak ada objek)'} "
            f"({len(anggota)} objek) dengan mode {mode}."
        )
        baris = tulis_catatan(ws, baris, paragraf)
        ws.cell(row=baris - 1, column=1).font = Font(size=11)
    itakhir = riwayat[-1]["iterasi"]
    p3 = (
        f"Setelah mode diperbarui dan dissimilarity dihitung kembali, tidak ditemukan "
        f"perubahan penempatan objek pada iterasi ke-{itakhir} (total error "
        f"{riwayat[-1]['error']}). Dengan demikian, algoritma berhenti karena keanggotaan "
        "cluster telah stabil."
    )
    p4 = (
        f"Jumlah cluster K={k} dipakai berdasarkan metode persentase penurunan error pada "
        f"sheet Elbow: penurunan error dari K={k - 1} ke K={k} sebesar {penurunan_k:.2f}% "
        f"(di bawah ambang {AMBANG_PENURUNAN:.0f}%)."
    )
    for paragraf in (p3, p4):
        baris = tulis_catatan(ws, baris, paragraf)
        ws.cell(row=baris - 1, column=1).font = Font(size=11)
        ws.cell(row=baris - 1, column=1).alignment = Alignment(wrap_text=False)
        baris += 1

    atur_lebar_kolom(ws)


# ================================================================ main
def muat_data():
    """Ambil dataset dari UCI; kalau offline, fallback ke car_evaluation.csv lokal."""
    try:
        car_evaluation = fetch_ucirepo(id=19)
        print(car_evaluation.metadata)
        print(car_evaluation.variables)
        df_fitur = car_evaluation.data.features.copy()
        df_target = car_evaluation.data.targets.copy()
        return df_fitur, df_target
    except Exception as e:  # pragma: no cover
        lokal = BASE_DIR / "car_evaluation.csv"
        if lokal.exists():
            print(f"[info] Fetch UCI gagal ({e}), memakai cache lokal: {lokal.name}")
            df = pd.read_csv(lokal)
            return df[FITUR], df[[TARGET]]
        raise


def main() -> None:
    # metadata UCI memakai karakter non-ASCII (mis. č) -> paksa stdout utf-8
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # 1. data ------------------------------------------------------------
    df_fitur, df_target = muat_data()
    df_gabung = pd.concat([df_fitur, df_target], axis=1)
    print(f"\nDataset dimuat: {df_gabung.shape[0]} baris, {df_gabung.shape[1]} kolom")

    # 2. ekspor dataset penuh -------------------------------------------
    path_full = BASE_DIR / "car_evaluation.csv"
    df_gabung.to_csv(path_full, index=False)
    print(f"Dataset diekspor -> {path_full.name}")

    # 3. sampel 30 baris -------------------------------------------------
    df_sampel = df_gabung.sample(n=JUMLAH_SAMPEL, random_state=SEED).reset_index()
    df_sampel = df_sampel.rename(columns={"index": "index_asli"})
    df_sampel.insert(0, "ID", id_objek(JUMLAH_SAMPEL))
    path_sampel = BASE_DIR / "sample_30.csv"
    df_sampel.to_csv(path_sampel, index=False)
    print(f"Sampel {JUMLAH_SAMPEL} baris diekspor -> {path_sampel.name}")

    X = df_sampel[FITUR].to_numpy(dtype=object)

    # 4. elbow ------------------------------------------------------------
    print("\n=== Elbow Method ===")
    df_elbow = tabel_elbow(X)
    print(df_elbow.to_string(index=False))
    k_opt, penurunan_k = pilih_k(df_elbow)
    print(f"\nK optimal = {k_opt} (penurunan error {penurunan_k:.2f}%)")

    # 5. K-Modes detail pada K optimal ------------------------------------
    hasil = kmodes_terbaik(X, k_opt)
    print(f"\n=== K-Modes K={k_opt} (centroid awal: {', '.join(hasil['id_awal'])}) ===")
    for r in hasil["riwayat"]:
        print(
            f"Iterasi {r['iterasi']}: total error = {r['error']}, "
            f"cluster = {np.bincount(r['labels'], minlength=k_opt).tolist()}"
        )
    print("Status:", "konvergen" if hasil["konvergen"] else "tidak konvergen")

    # 6. tulis Excel -------------------------------------------------------
    wb = Workbook()
    wb.remove(wb.active)
    sheet_elbow(wb, df_elbow, k_opt, penurunan_k, JUMLAH_SAMPEL)
    sheet_kmodes(wb, df_sampel, k_opt, hasil, penurunan_k)
    path_xlsx = BASE_DIR / "hasil_kmodes_car_evaluation.xlsx"
    wb.save(path_xlsx)
    print(f"\nExcel berhasil ditulis -> {path_xlsx.name}")


if __name__ == "__main__":
    main()
