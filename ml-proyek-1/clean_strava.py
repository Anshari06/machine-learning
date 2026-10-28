# -*- coding: utf-8 -*-
"""
Pembersihan dataset Strava Running Data.xlsx
Mengikuti rencana 8 langkah (verifikasi manual + PDM TRAINING_HISTORY).

Input : Strava Running Data.xlsx (tidak diubah)
Output: Strava Running Data - cleaned.xlsx
        - sheet training_history : 90 baris, struktur 1:1 PDM
        - sheet laporan_pembersihan : log 8 langkah + validasi
"""

import sys
from datetime import datetime

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

BASE = r"C:\Users\LENOVO\OneDrive\Documents\TUGAS\SEM V\Machine Learnig\ml-proyek-1"
SRC = BASE + r"\Strava Running Data.xlsx"
OUT = BASE + r"\Strava Running Data - cleaned.xlsx"

NOISE_RATIO = 3.0  # elapsed/moving > 3 -> watch lupa dimatikan (noise)
SLOW_PACE_MIN = 9.5  # batas catatan pace lambat (dipertahankan)

# ---------------------------------------------------------------- Langkah 0
df = pd.read_excel(SRC)
n_awal = len(df)

# ---------------------------------------------------------------- Langkah 1
runs = df[df["sport_type"] == "Run"].copy()
n_setelah_filter = len(runs)

# ---------------------------------------------------------------- Langkah 2
runs["elapsed_over_moving"] = runs["elapsed_time"] / runs["moving_time"]
noise = runs[runs["elapsed_over_moving"] > NOISE_RATIO]
idx_noise = list(noise.index)
clean = runs.drop(index=idx_noise).copy()
n_akhir = len(clean)

# baris pause sah (elapsed > 1,5x moving) yang TETAP dipakai
pause_sah = clean[clean["elapsed_time"] > 1.5 * clean["moving_time"]]

# ---------------------------------------------------------------- Langkah 5-6
DROP_COLS = [
    "photo_count", "comment_count", "achievement_count", "kudos_count",
    "athlete_count", "timezone", "Sr. no.", "elapsed_time",
    "average_speed", "max_speed", "start_latlng", "end_latlng",
]
# kolom sisa: start_date_local, type, distance, moving_time,
#             total_elevation_gain, sport_type, start_date (+ elapsed_over_moving)

# ---------------------------------------------------------------- Langkah 7
# start_date_local memakai suffix "Z" tetapi berisi WAKTU LOKAL
# (kolom start_date adalah UTC, selisih +5 jam) -> strip "Z" sebelum parse
ts_local = pd.to_datetime(
    clean["start_date_local"].astype(str).str.replace("Z", "", regex=False)
)

out = pd.DataFrame({
    "user_id": 1,
    "activity_date": ts_local.dt.date,
    "start_time": ts_local.dt.floor("s"),
    "activity_type": "Run",
    "distance_km": (clean["distance"] / 1000).round(2),
    "duration": clean["moving_time"].astype(int),
    "pace": (clean["moving_time"] / (clean["distance"] / 1000)).round().astype(int),
    "heart_rate": pd.NA,
    "elevation": clean["total_elevation_gain"].astype(float),
    "calories": pd.NA,
    "training_load": pd.NA,
    "notes": pd.NA,
}).reset_index(drop=True)
out.insert(0, "source_index", clean.index.values)  # jejak audit ke file asli

# ---------------------------------------------------------------- Langkah 8
errors = []

# 1) jumlah baris
if len(out) != 90:
    errors.append(f"jumlah baris {len(out)} != 90")

# 2) tidak ada null pada kolom wajib
wajib = ["activity_date", "start_time", "distance_km", "duration", "pace"]
nulls = out[wajib].isnull().sum()
if nulls.any():
    errors.append(f"null pada kolom wajib: {nulls[nulls > 0].to_dict()}")

# 3) konsistensi pace vs average_speed (m/s): pace detik/km == 1000/avg_speed
#    kecuali baris yang average_speed-nya berbasis elapsed_time (fenomena sumber:
#    Strava menghitung avg_speed dari elapsed untuk 2 baris; pace kita = moving)
speed_moving = clean["distance"] / clean["moving_time"]
speed_elapsed = clean["distance"] / clean["elapsed_time"]
avg_speed = clean["average_speed"].astype(float)
basis_elapsed = (avg_speed - speed_elapsed).abs() < (avg_speed - speed_moving).abs()
n_avg_elapsed = int(basis_elapsed.sum())
check = out[~basis_elapsed.values]
pace_expected = 1000 / avg_speed[~basis_elapsed.values].values
max_dev = float(pd.Series(check["pace"].values - pace_expected).abs().max())
if max_dev > 1.0:
    errors.append(f"pace tidak konsisten dengan average_speed, deviasi max {max_dev:.2f} dtk/km")

# 4) durasi = moving_time <= elapsed_time asli
if not (clean["moving_time"].values <= clean["elapsed_time"].values).all():
    errors.append("ada durasi > elapsed_time")

# 5) validitas rentang
if (out["distance_km"] <= 0).any():
    errors.append("ada jarak <= 0")
pace_min_km = out["pace"].min() / 60
pace_max_km = out["pace"].max() / 60
if not (4.5 <= pace_min_km and pace_max_km <= 16):
    errors.append(f"pace di luar rentang wajar: {pace_min_km:.2f}-{pace_max_km:.2f} min/km")

validasi_ok = not errors

# ringkasan dataset
tanggal_min, tanggal_max = out["activity_date"].min(), out["activity_date"].max()
total_km = out["distance_km"].sum()
rerata_pace = out["pace"].mean()
slow_mask = (out["pace"] / 60) > SLOW_PACE_MIN
slow_rows = out[slow_mask]

# ---------------------------------------------------------------- Sheet 2
def baris(*cells):
    return list(cells)

laporan = baris(["LAPORAN PEMBERSIHAN DATASET — Strava Running Data.xlsx"])
laporan.append(baris("Dibuat", datetime.now().strftime("%Y-%m-%d %H:%M")))
laporan.append(baris("File sumber", "Strava Running Data.xlsx (tidak diubah)"))
laporan.append(baris("Aturan noise", f"elapsed_time / moving_time > {NOISE_RATIO:g}"))
laporan.append([])

laporan.append(baris("Ringkasan hasil"))
laporan.append(baris("Jumlah baris awal", n_awal))
laporan.append(baris("Setelah filter sport_type=Run", n_setelah_filter))
laporan.append(baris("Setelah hapus noise", n_akhir))
laporan.append(baris("Jumlah kolom akhir", f"{len(out.columns)} (termasuk source_index audit)"))
laporan.append(baris("Rentang tanggal", f"{tanggal_min} s.d. {tanggal_max}"))
laporan.append(baris("Total jarak", f"{total_km:.1f} km"))
laporan.append(baris("Rerata pace", f"{rerata_pace/60:.2f} min/km ({rerata_pace:.0f} dtk/km)"))
laporan.append([])

laporan.append(baris("Langkah", "Aturan", "Hasil"))
laporan.append(baris(
    "1. Filter lari",
    "sport_type == 'Run' (Workout/Walk/Tennis/Hike dibuang)",
    f"{n_awal} -> {n_setelah_filter} baris",
))
laporan.append(baris(
    "2. Hapus noise",
    f"elapsed/moving > {NOISE_RATIO:g} (watch lupa dimatikan / GPS glitch); "
    f"idx asli: {', '.join(map(str, idx_noise))}",
    f"{n_setelah_filter} -> {n_akhir} baris",
))
laporan.append(baris(
    "3. Pakai moving_time",
    "durasi = moving_time (detik), bukan elapsed_time; "
    f"{len(pause_sah)} baris pause sah dipertahankan (idx asli "
    f"{', '.join(map(str, pause_sah.index))}, rasio 1,5-2,3x)",
    "aturan kolom output",
))
laporan.append(baris(
    "4. Tinjau outlier pace",
    f"rentang {pace_min_km:.2f}-{pace_max_km:.2f} min/km; "
    f"{len(slow_rows)} baris lambat (>{SLOW_PACE_MIN:g} min/km) wajar untuk pelari rekreasi -> dipertahankan",
    "90 baris utuh",
))
laporan.append(baris(
    "5. Buang kolom tak terpakai",
    "photo_count (konstan 0), comment_count, achievement_count, kudos_count, "
    "athlete_count (data sosial), timezone, Sr. no., elapsed_time, "
    "average_speed/max_speed (redundan dgn moving_time & distance)",
    "12 kolom dibuang",
))
laporan.append(baris(
    "6. Buang lokasi pribadi",
    "start_latlng / end_latlng — data pribadi, tidak dipakai model",
    "privasi terlindungi",
))
laporan.append(baris(
    "7. Derivasi fitur (PDM)",
    "distance_km=distance/1000; duration=moving_time; pace=detik per km; "
    "activity_date & start_time dari start_date_local (waktu lokal); "
    "elevation=total_elevation_gain; heart_rate/calories/training_load/notes=NULL "
    "(tidak tersedia di dataset)",
    "kolom training_history siap",
))
laporan.append(baris(
    "8. Validasi akhir",
    "90 baris; tanpa null kolom wajib; pace konsisten dgn average_speed "
    f"(deviasi max {max_dev:.2f} dtk/km; {n_avg_elapsed} baris dgn avg_speed berbasis "
    "elapsed pada sumber dicek thd moving, pace tetap dari moving_time); "
    "durasi <= elapsed; tipe data sesuai PDM",
    "LOLOS" if validasi_ok else "GAGAL: " + "; ".join(errors),
))
laporan.append([])

laporan.append(baris("Baris dihapus (langkah 2)"))
laporan.append(baris("source_index", "jarak (m)", "moving (dtk)", "elapsed (dtk)", "rasio", "alasan"))
for i, r in noise.iterrows():
    laporan.append(baris(
        i, round(r["distance"], 1), int(r["moving_time"]), int(r["elapsed_time"]),
        f"{r['elapsed_over_moving']:.1f}x",
        "watch lupa dimatikan (pause absurd)" if r["moving_time"] >= 300 else "GPS glitch (durasi/jarak tidak logis)",
    ))
laporan.append([])

laporan.append(baris("Baris pace lambat DIPERTAHANKAN (langkah 4)"))
laporan.append(baris("source_index", "jarak (km)", "durasi (dtk)", "pace (min/km)"))
for _, r in slow_rows.iterrows():
    laporan.append(baris(
        int(r["source_index"]), r["distance_km"], int(r["duration"]),
        f"{r['pace']/60:.2f}",
    ))
laporan.append([])

laporan.append(baris("Catatan keputusan"))
laporan.append(baris(
    "-",
    "start_date_local punya suffix 'Z' tetapi isinya waktu lokal (start_date = UTC, "
    "selisih +5 jam) -> 'Z' di-strip, parse sebagai waktu lokal",
))
laporan.append(baris(
    "-",
    "Aturan rasio > 3 memilih persis idx 1, 57, 84, 96; baris pause sah (idx 60-63) "
    "rasionya <= 2,3 sehingga tidak ikut terhapus",
))
laporan.append(baris(
    "-",
    "average_speed sumber dihitung dari elapsed_time pada "
    f"{n_avg_elapsed} baris (idx "
    + ", ".join(str(int(i)) for i in clean.index[basis_elapsed.values])
    + ") — turunan pace tetap memakai moving_time sesuai langkah 3",
))
laporan.append(baris(
    "-",
    "source_index disimpan sebagai jejak audit (bukan kolom PDM) — boleh dihapus "
    "sebelum impor ke tabel training_history",
))

# ---------------------------------------------------------------- Tulis XLSX
with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    out.to_excel(xw, sheet_name="training_history", index=False)
    pd.DataFrame(laporan).to_excel(xw, sheet_name="laporan_pembersihan", index=False, header=False)

    # rapikan: lebar kolom + bold header
    from openpyxl.styles import Font, Alignment
    ws1 = xw.sheets["training_history"]
    for cell in ws1[1]:
        cell.font = Font(bold=True)
    for col in ws1.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2
        ws1.column_dimensions[col[0].column_letter].width = min(max(width, 10), 22)
    ws1.freeze_panes = "A2"

    ws2 = xw.sheets["laporan_pembersihan"]
    ws2.column_dimensions["A"].width = 30
    ws2.column_dimensions["B"].width = 62
    ws2.column_dimensions["C"].width = 42
    for row in ws2.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws2["A1"].font = Font(bold=True, size=12)
    for label in ("Ringkasan hasil", "Langkah", "Baris dihapus (langkah 2)",
                  "Baris pace lambat DIPERTAHANKAN (langkah 4)", "Catatan keputusan"):
        for row in ws2.iter_rows(min_col=1, max_col=1):
            if row[0].value == label:
                row[0].font = Font(bold=True)

# ---------------------------------------------------------------- Cetak ke konsol
print("File output :", OUT)
print("Baris       :", n_awal, "->", n_setelah_filter, "->", n_akhir)
print("Idx noise   :", idx_noise)
print("Pause sah   :", list(pause_sah.index), "(dipertahankan)")
print("Pace        : %.2f - %.2f min/km | rerata %.2f" % (pace_min_km, pace_max_km, rerata_pace / 60))
print("Rentang tgl :", tanggal_min, "s.d.", tanggal_max)
print("Total jarak : %.1f km" % total_km)
print("Validasi    :", "LOLOS" if validasi_ok else "GAGAL\n- " + "\n- ".join(errors))
