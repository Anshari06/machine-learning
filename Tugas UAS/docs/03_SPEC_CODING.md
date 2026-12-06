# 03 — Spesifikasi Coding

Dokumen ini adalah **aturan keras**. Dibaca manusia dan AI coder. Kalau ada yang ambigu, jangan menebak diam-diam: tulis asumsi di bagian atas jawaban, lalu lanjut.

---

## 1. Konteks singkat (untuk AI coder)

Proyek: klasifikasi biner `y` (yes/no) pada Bank Marketing (`bank-full.csv`) memakai **1D-CNN**, dibandingkan di 6 skenario. Baca `README.md` dan `docs/01_TUJUAN_DAN_KONSEP.md` sebelum menulis kode. Bahasa komentar kode: Indonesia, singkat. Nama fungsi dan variabel: Inggris.

---

## 2. Lingkungan

- Python 3.10 atau 3.11.
- Library: `numpy`, `pandas`, `scikit-learn`, `imbalanced-learn`, `tensorflow` (Keras), `matplotlib`, `joblib`, `streamlit`, `pytest`.
- **Kunci versi sebelum menulis kode.** Di Colab/venv yang akan dipakai, jalankan lalu salin ke `requirements.txt` (dengan `==`):
  ```python
  import sys, numpy, pandas, sklearn, imblearn, tensorflow
  print(sys.version); print(numpy.__version__, pandas.__version__)
  print(sklearn.__version__, imblearn.__version__, tensorflow.__version__)
  ```
- Dilarang menambah dependensi di luar daftar tanpa persetujuan tim.
- Path relatif dari root repo (`data/bank-full.csv`, `artifacts/...`). Dilarang hard-code path absolut.

---

## 3. Konstanta global (satu tempat: `src/config.py`)

```python
SEED = 42
DATA_PATH = "data/bank-full.csv"
TARGET = "y"
DROP_COLS = ["duration"]
BINARY_COLS = ["default", "housing", "loan"]          # yes/no -> 1/0
ONEHOT_COLS = ["job", "marital", "education", "contact", "month", "poutcome"]
NUMERIC_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]  # setelah duration dibuang
TEST_SIZE = 0.2
VAL_SIZE = 0.1          # dari train
PCA_VARIANCE = 0.95
THRESHOLD = 0.5
PREDICT_BATCH = 256

# hyperparameter default (diganti hasil tuning S1, lalu DIKUNCI)
PARAMS = {"lr": 1e-3, "batch_size": 32, "dropout": 0.3, "epochs": 50, "patience": 7}

TUNING_GRID = {
    "lr": [1e-3, 5e-4],
    "batch_size": [32, 64],
    "dropout": [0.3, 0.5],
}   # 8 kombinasi
```

Seed di awal setiap run:
```python
import random, numpy as np, tensorflow as tf
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
```

---

## 4. Kontrak fungsi

### `src/preprocess.py` (milik A)

```python
def load_data(path: str = DATA_PATH, drop_duration: bool = True) -> pd.DataFrame:
    """Baca CSV (sep=';'), map y: no->0, yes->1, buang 'duration' bila drop_duration.
    Cetak jumlah NaN per kolom dan jumlah 'unknown' per kolom kategorikal.
    Tidak menghapus 'unknown' (diperlakukan sebagai kategori)."""

def encode_and_split(df: pd.DataFrame):
    """1) kolom biner default/housing/loan: yes->1, no->0 (assert tidak ada nilai lain)
       2) one-hot ONEHOT_COLS dengan pd.get_dummies(..., drop_first=False, dtype='float32')
       3) semua kolom jadi float32
       4) simpan artifacts/columns.json (urutan kolom) dan artifacts/categories.json
          (kategori per kolom, untuk dropdown UI)
       5) train_test_split(test_size=0.2, stratify=y, random_state=SEED)
       return X_train, X_test, y_train, y_test   # DataFrame/Series, BELUM di-scale"""

def scale_and_reduce(X_train, X_test, use_pca: bool):
    """MinMaxScaler.fit(X_train) -> transform keduanya.
    Jika use_pca: PCA(n_components=PCA_VARIANCE, random_state=SEED).fit(Xtr_scaled) -> transform keduanya.
    return Xtr, Xte, scaler, pca_or_None, info
    info = {"n_features_in": int, "n_features_out": int, "pca_time_s": float}"""

def make_val_split(Xtr, ytr, val_size: float = VAL_SIZE):
    """train_test_split(stratify=ytr, random_state=SEED).
    return Xfit, Xval, yfit, yval
    Dipanggil SETELAH scale_and_reduce dan SEBELUM resample."""

def resample(Xfit, yfit, method):
    """method in {None, 'smote', 'rus'}. Hanya untuk bagian fit.
    smote: SMOTE(random_state=SEED, k_neighbors=5, sampling_strategy='auto')
    rus:   RandomUnderSampler(random_state=SEED, sampling_strategy='auto')
    return Xres, yres, resample_time_s   (None -> kembalikan input apa adanya, waktu 0)"""
```

**Jumlah fitur yang diharapkan setelah encoding: 47** (6 numerik + 3 biner + 38 one-hot: job 12, marital 3, education 4, contact 3, month 12, poutcome 4). Cetak `X_train.shape`. Kalau tidak 47, **berhenti dan cek**, jangan dipaksa lolos.

### `src/model.py` (milik B)

```python
def build_cnn(n_features: int, lr: float = 1e-3, dropout: float = 0.3) -> keras.Model:
    """Input(shape=(n_features, 1))
       Conv1D(64, 3, padding='same', activation='relu') -> BatchNormalization -> MaxPooling1D(2)
       Conv1D(128, 3, padding='same', activation='relu') -> BatchNormalization -> MaxPooling1D(2)
       Dropout(dropout) -> Flatten -> Dense(64, relu) -> Dropout(dropout) -> Dense(1, sigmoid)
       Jika n_features < 16: hilangkan MaxPooling kedua.
       compile: Adam(lr), loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')]"""
```

### `src/evaluate.py` (milik B)

```python
def evaluate(model, Xte, yte, threshold: float = THRESHOLD) -> dict:
    """proba = model.predict(Xte[..., None], batch_size=PREDICT_BATCH, verbose=0).ravel()
       Waktu: time.perf_counter() hanya di sekitar predict -> test_time_s
       pred = (proba >= threshold).astype(int)
       Kembalikan: accuracy, precision, recall, f1 (kelas 1: pos_label=1, zero_division=0),
                   auc = roc_auc_score(yte, proba)  # dari probabilitas, bukan label
       Simpan juga confusion matrix dan kurva ROC (fpr, tpr)."""
```

### `src/run_scenarios.py` (milik B)

```python
def run_scenario(name: str, use_pca: bool, resample_method, params: dict) -> dict:
    """URUTAN WAJIB, tidak boleh diubah:
       1) set seed
       2) X_train, X_test, y_train, y_test = encode_and_split(load_data())
       3) Xtr, Xte, scaler, pca, info = scale_and_reduce(X_train, X_test, use_pca)
       4) Xfit, Xval, yfit, yval = make_val_split(Xtr, y_train)
       5) Xres, yres, t_res = resample(Xfit, yfit, resample_method)   # val TIDAK di-resample
       6) model = build_cnn(Xres.shape[1], params['lr'], params['dropout'])
       7) t0 = perf_counter(); model.fit(Xres[..., None], yres,
              validation_data=(Xval[..., None], yval),
              epochs=params['epochs'], batch_size=params['batch_size'],
              callbacks=[EarlyStopping(monitor='val_auc', mode='max',
                                       patience=params['patience'], restore_best_weights=True)],
              verbose=2); train_time_s = perf_counter() - t0
       8) metrik = evaluate(model, Xte, y_test)
       9) simpan artifacts/<name>/: model.keras, scaler.joblib, pca.joblib (jika ada),
          history.csv, roc.png, confusion_matrix.png, metrics.json
       10) return satu baris dict sesuai skema results.csv"""
```

Skenario dipanggil dari satu loop:

| name | use_pca | resample_method |
|---|---|---|
| S1 | False | None |
| S2 | True | None |
| S3 | False | 'smote' |
| S4 | False | 'rus' |
| S5 | True | 'smote' |
| S6 | True | 'rus' |

Fungsi tuning (`tune_s1()`) memakai `run_scenario` yang sama dengan `use_pca=False, resample_method=None`, mengganti `params` dari `TUNING_GRID`. Skor tuning = `val_auc` terbaik dari history, **bukan skor test**. Hasil terbaik ditulis ke `artifacts/tuning.csv`, lalu `PARAMS` di `config.py` diperbarui dan dikunci.

---

## 5. Skema `artifacts/results.csv`

| kolom | isi |
|---|---|
| `skenario` | S1..S6 |
| `pca` | True/False |
| `resampling` | none / smote / rus |
| `n_fitur_in` | fitur sebelum PCA (47) |
| `n_fitur_out` | fitur yang masuk model |
| `n_fit`, `n_val`, `n_test` | jumlah baris fit (setelah resampling), val, test |
| `accuracy`, `precision`, `recall`, `f1`, `auc` | metrik di **test asli**, kelas "yes" untuk precision/recall/f1 |
| `train_time_s`, `test_time_s` | waktu `fit` dan `predict` |
| `pca_time_s`, `resample_time_s` | waktu tahap pendukung (0 jika tidak dipakai) |
| `epochs_run` | epoch yang benar-benar jalan sebelum early stopping |

Jumlah baris yang diharapkan (verifikasi, bukan asumsi): train 36.168, test 9.043 (dari 45.211, `test_size=0.2`). `n_test` harus **identik** di keenam skenario.

## 6. `artifacts/meta.json`

Berisi: seed, `drop_duration`, threshold, `PARAMS` terkunci, versi library, tipe hardware (GPU/CPU), skenario terbaik beserta alasannya. Dibuat otomatis oleh B setelah S1–S6 selesai.

---

## 7. Daftar larangan

1. Dilarang `fit` scaler, PCA, SMOTE, atau RUS pada data test atau pada data yang belum di-split.
2. Dilarang resampling pada validation atau test.
3. Dilarang memakai `validation_split` Keras. Selalu `validation_data=(Xval, yval)`.
4. Dilarang memilih hyperparameter atau skenario berdasarkan skor test. Tuning pakai `val_auc`. Pemilihan model terbaik memakai aturan #12 README (dari hasil test yang dilaporkan sekali, tanpa melatih ulang).
5. Dilarang melatih ulang model setelah melihat hasil test.
6. Dilarang mengubah hyperparameter antar skenario S2–S6.
7. Dilarang menulis ulang logika per skenario. Satu `run_scenario()`.
8. Dilarang mengubah signature fungsi tanpa memperbarui dokumen ini dan memberi tahu tim.
9. Dilarang memakai `class_weight`, augmentasi, atau metode di luar yang dikunci.
10. Dilarang melaporkan akurasi saja. Precision, recall, f1, AUC, dan waktu selalu ikut.
11. Dilarang memakai `duration` di skenario mana pun (kecuali fungsi ablation yang diberi nama jelas dan hasilnya tidak masuk `results.csv`).
12. Dilarang mengubah `random_state`/`SEED`.
13. Dilarang menaruh state tersembunyi di notebook. Notebook harus bisa **Restart & Run All**.

---

## 8. Tes wajib (`tests/test_pipeline.py`)

Jalankan dengan `pytest -q`. Semua harus lolos sebelum eksperimen final.

```python
def test_split_sizes_and_stratify():
    # len(X_test) == 9043, len(X_train) == 36168
    # proporsi y=1 di train dan test sama dengan aslinya (selisih < 0.005)

def test_no_index_overlap():
    # set(X_train.index) & set(X_test.index) == set()

def test_scaler_fit_on_train_only():
    # scaler.data_min_ dan data_max_ sama dengan min/max X_train, bukan data gabungan

def test_pca_fit_on_train_only():
    # pca.n_features_in_ == jumlah fitur X_train; n_components_ <= n_features_in_
    # (cek: fit ulang PCA pada Xtr memberi explained_variance_ yang sama)

def test_val_is_not_resampled():
    # proporsi y=1 di yval ~ proporsi asli (selisih < 0.01), len(yval) ~ 10% dari train

def test_resample_only_changes_fit():
    # setelah resample: SMOTE -> kelas seimbang & len naik; RUS -> kelas seimbang & len turun
    # Xte dan y_test tidak berubah (cek hash/shape)

def test_no_nan_and_dtype():
    # tidak ada NaN, semua kolom float32

def test_feature_count():
    # jumlah kolom hasil encoding == 47 (jika beda, tes gagal dan tim cek manual)

def test_columns_json_matches():
    # urutan kolom X_train == isi artifacts/columns.json

def test_test_size_identical_across_scenarios():
    # n_test sama di S1..S6 (baca dari results.csv)
```

---

## 9. Spesifikasi UI (`app/app.py`, milik C)

- Muat artefak dari `artifacts/<skenario_terbaik>/` (nama skenario dibaca dari `meta.json`).
- Form input 15 fitur mentah: numerik (`age`, `balance`, `day`, `campaign`, `pdays`, `previous`) pakai `number_input`; biner (`default`, `housing`, `loan`) pakai `selectbox` yes/no; kategorikal (`job`, `marital`, `education`, `contact`, `month`, `poutcome`) pakai `selectbox` dengan opsi dari `categories.json`.
- Pipeline inferensi (urutan wajib):
  1. DataFrame satu baris dari input.
  2. Map biner yes/no → 1/0.
  3. One-hot, lalu `reindex(columns=columns.json, fill_value=0)`.
  4. `scaler.transform`.
  5. `pca.transform` **hanya jika** skenario terbaik memakai PCA.
  6. Reshape `(1, n_fitur, 1)`, `model.predict`.
  7. Tampilkan probabilitas "yes" dan label (threshold 0,5).
- **Tidak ada resampling di inferensi.**
- Tampilkan juga nama skenario yang dipakai dan metrik test-nya (dari `results.csv`).
- Tangani input tidak valid (kosong, di luar rentang) dengan pesan yang jelas, bukan crash.
- Harus jalan dengan `streamlit run app/app.py` dari repo hasil `git clone` bersih.

---

## 10. Template prompt untuk AI coder

Salin, ganti bagian `[TUGAS]`. **Satu tugas per sesi.**

**Template umum**
```
Kamu asisten coding untuk proyek UAS ML kami. Baca dulu SELURUH isi README.md,
docs/01_TUJUAN_DAN_KONSEP.md, dan docs/03_SPEC_CODING.md yang kutempel di bawah.
Ikuti signature, urutan, konstanta, dan daftar larangan di spec PERSIS.
Jika ada yang ambigu, tulis asumsimu di awal jawaban lalu lanjut.
Jangan menambah dependensi, jangan mengubah signature, jangan menulis file di luar yang diminta.

TUGAS: [TUGAS]

Keluaran: hanya file yang diminta (kode lengkap, siap jalan) + 3-5 baris cara mengujinya.
```

**Contoh isi [TUGAS]**
- A: `Tulis src/config.py dan src/preprocess.py sesuai bagian 3 dan 4 spec, plus tests/test_pipeline.py bagian preprocessing sesuai bagian 8.`
- B1: `Tulis src/model.py (build_cnn) dan src/evaluate.py sesuai spec bagian 4.`
- B2: `Tulis src/run_scenarios.py: run_scenario(), loop S1-S6, dan tune_s1() sesuai spec bagian 4 dan 5. Gunakan fungsi dari preprocess.py, model.py, evaluate.py yang sudah ada (kutempel di bawah).`
- C: `Tulis app/app.py sesuai spec bagian 9. Tersedia artefak: columns.json, categories.json, meta.json, scaler.joblib, (pca.joblib opsional), model.keras.`
- Review: `Periksa kode berikut terhadap daftar larangan (bagian 7) dan tes (bagian 8). Tulis pelanggaran yang kamu temukan beserta nomor aturannya, jangan menulis ulang kode kalau tidak ada pelanggaran.`

**Setelah AI menjawab, manusia wajib:**
1. Menjalankan kode sendiri. Cek `X.shape` (47 fitur), distribusi kelas train vs test, dan `pytest -q`.
2. Membaca kode, bukan cuma outputnya. Cari: `fit` di tempat yang salah, `validation_split`, `duration` yang masih ada.
3. Menguji S1 end-to-end sebelum menjalankan S2–S6.
4. Tidak mencampur kode dari beberapa sesi AI berbeda tanpa menjalankan tes ulang.
