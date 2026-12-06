# LAPORAN TUGAS — Klasifikasi Citra MRI Otak dengan CNN Custom (Mini-DenseNet 2D)

**Nama        :** Muhammad Anshari Shidqi
**NIM         :** 434241075
**Kelas       :** (isi kelas)
**Mata Kuliah :** Machine Learning — Tugas Klasifikasi Gambar
**Dataset     :** `dataset/archive` — Brain Tumor MRI Dataset (5.600 training + 1.600 testing, 4 kelas)
**Metode      :** Klasifikasi gambar dengan CNN **from scratch** (Keras Functional API, TensorFlow 2.21, tanpa pretrained)
**File program:** `tm-12-cnn-brain-tumor/cnn_brain_tumor.py` (versi Colab: `cnn_brain_tumor.ipynb`)

---

## 1. Pendahuluan

Tugas ini membangun model klasifikasi citra MRI otak dari nol dengan arsitektur **Custom Mini-DenseNet 2D**. Berbeda dari pendekatan klasik yang menumpuk `Conv → BatchNorm → MaxPooling` lalu `Flatten`, arsitektur ini memakai **koneksi Concat pada Dense Block** sehingga setiap fitur yang diekstrak diteruskan ke seluruh layer sesudahnya. Pilihan ini menjawab dua kelemahan CNN bertumpuk biasa: informasi yang hilang karena terus di-pool, dan sinyal gradien yang melemah saat jaringan makin dalam.

Model dibuat sepenuhnya dari nol tanpa transfer learning, agar bobotnya dapat dijelaskan dan dievaluasi secara transparan. Ukuran gambar dibatasi 128×128 agar pelatihan tetap memungkinkan di perangkat tanpa GPU.

---

## 2. Deskripsi Dataset

**Sumber:** `dataset/archive/` — struktur `Training/<kelas>` dan `Testing/<kelas>` dengan 4 kelas: `glioma`, `meningioma`, `notumor`, `pituitary`.

| Split | glioma | meningioma | notumor | pituitary | **Total** |
|---|---|---|---|---|---|
| Training (sumber) | 1.400 | 1.400 | 1.400 | 1.400 | **5.600** |
| Testing | 400 | 400 | 400 | 400 | **1.600** |

Pembagian 80/20 dilakukan **hanya di folder Training**. Folder Testing tidak disentuh sama sekali sampai tahap evaluasi akhir:

| Subset | glioma | meningioma | notumor | pituitary | **Total** |
|---|---|---|---|---|---|
| Train (80%) | 1.140 | 1.125 | 1.100 | 1.115 | **4.480** |
| Validation (20%) | 260 | 275 | 300 | 285 | **1.120** |

**Karakteristik data:**

- Seimbang sempurna di tingkat folder (1.400/kelas training, 400/kelas testing) — tidak perlu pembobotan kelas.
- `validation_split` bawaan TensorFlow **tidak stratified**, sehingga jumlah validasi per kelas berada di rentang 260–300 (bukan rata 280). Ini dicatat sebagai keterbatasan pada Bagian 9.
- Format `.jpg` dengan `label_mode="int"` → loss yang dipakai `sparse_categorical_crossentropy`.

---

## 3. Arsitektur Model — Custom Mini-DenseNet 2D

| Bagian | Komposisi | Output shape |
|---|---|---|
| Input | — | 128 × 128 × 3 |
| Stem | Conv2D 32 (3×3, same) → BatchNorm → ReLU | 128 × 128 × 32 |
| Dense Block 1 | 4 × [BN → ReLU → Conv2D 16 (3×3, same)] → Concat | 128 × 128 × 96 |
| Transition 1 | BN → ReLU → Conv2D 48 (1×1) → AveragePooling2D(2) | 64 × 64 × 48 |
| Dense Block 2 | 4 × [BN → ReLU → Conv2D 16] → Concat | 64 × 64 × 112 |
| Transition 2 | BN → ReLU → Conv2D 56 (1×1) → AveragePooling2D(2) | 32 × 32 × 56 |
| Dense Block 3 | 4 × [BN → ReLU → Conv2D 16] → Concat | 32 × 32 × 120 |
| Transition 3 | BN → ReLU → Conv2D 60 (1×1) → AveragePooling2D(2) | 16 × 16 × 60 |
| Kepala | GlobalAveragePooling2D → Dense 128 (ReLU) → Dropout 0.4 | 128 |
| Output | Dense 4 (softmax) | 4 |

**Total parameter: 152.232** (149.848 trainable, 2.384 non-trainable — statistik gerak `BatchNormalization`).

Alasan keputusan desain:

- **Concat, bukan Add** (beda dari ResNet): fitur tiap layer dikirim utuh ke layer berikutnya, jadi tidak ada informasi yang terkompresi paksa di setiap blok.
- **Growth rate 16**: tiap layer hanya menambah 16 kanal, sehingga total parameter tetap kecil dan risiko overfitting rendah untuk 4.480 gambar train.
- **AveragePooling, bukan MaxPooling**: pemadatan rata-rata mempertahankan konteks global, tidak seperti MaxPooling yang hanya menyimpan nilai ekstrem.
- **Tanpa MaxPooling sama sekali** — seluruh downsampling lewat AveragePooling di Transition Layer, sehingga resolusi spasial terjaga sampai blok terakhir.
- **GlobalAveragePooling** menggantikan `Flatten`, sehingga parameter kepala jauh lebih kecil dan model lebih tahan terhadap pergeseran posisi objek.

---

## 4. Data Pipeline dan Metodologi

| Langkah | Implementasi |
|---|---|
| Resize | 128×128, RGB, batch 32 |
| Normalisasi | `Rescaling(1/255)` di dalam pipeline data |
| Augmentasi (hanya train) | `RandomFlip("horizontal")`, `RandomRotation(0.03)`, `RandomZoom(0.1)` — tanpa vertical flip |
| Split | `validation_split=0.2`, `subset="training"/"validation"`, `seed=42` |
| Performa | `cache()` **sebelum** augmentasi (agar augmentasi tetap acak tiap epoch) + `shuffle(1000)` + `prefetch(AUTOTUNE)` |
| Optimizer | Adam `learning_rate=1e-3` |
| Loss | `sparse_categorical_crossentropy`, metrik `accuracy` |
| Callback | `ReduceLROnPlateau(val_loss, factor=0.5, patience=3)`, `EarlyStopping(patience=7, restore_best_weights=True)`, `ModelCheckpoint(save_best_only)` |
| Epoch | Maksimal 25 |
| Seed | `tf.keras.utils.set_random_seed(42)` agar reproducible |

Alat: Python 3.10 · TensorFlow 2.21 (CPU, Windows) · scikit-learn · seaborn/matplotlib.

---

## 5. Hasil Training

Training dihentikan **EarlyStopping di epoch 22**, dan bobot terbaik diambil dari **epoch 15**.

| Epoch | Train acc | Val acc | Val loss | Learning rate | Catatan |
|---|---|---|---|---|---|
| 1 | 0,6576 | 0,2330 | 3,0068 | 1e-3 | mulai |
| 5 | 0,7980 | 0,5527 | 1,1626 | 5e-4 | LR sudah turun 1× (epoch 4) |
| 10 | 0,8440 | 0,7670 | 0,6352 | 5e-4 | |
| 15 | 0,8609 | **0,8402** | **0,4347** | 5e-4 | **val terbaik → model disimpan** |
| 18 | 0,8757 | 0,7250 | 0,8115 | 2,5e-4 | LR turun ke-2 |
| 22 | 0,9123 | 0,7875 | 0,6483 | 1,25e-4 | **EarlyStopping** |

Kurva training menunjukkan pola penting: **train accuracy naik stabil sampai 0,9123, tetapi validation loss berfluktuasi liar** (epoch 8 = 4,7769; epoch 14 = 3,0093) padahal validation accuracy masih bergerak naik. Akibatnya `ReduceLROnPlateau` memotong learning rate terlalu dini (epoch 4) saat val_accuracy belum stabil, sehingga model kehilangan kesempatan konvergensi lebih lanjut.

![Kurva training](figures/02_kurva_training.png)

Waktu total pelatihan: **2 jam 12 menit** di CPU (Windows, tanpa GPU).

---

## 6. Hasil Evaluasi

### 6.1 Metrik utama (1.600 data testing)

| Metrik | Nilai |
|---|---|
| Test accuracy | **77,69%** (1.243 dari 1.600 benar) |
| Test loss | 0,8478 |
| Macro precision | 0,8229 |
| Macro recall | 0,7769 |
| Macro F1 | 0,7696 |
| Jumlah prediksi salah | 357 |

### 6.2 Classification report

```
              precision    recall  f1-score   support

      glioma     0.9897    0.4800    0.6465       400
  meningioma     0.6274    0.8125    0.7081       400
     notumor     0.7392    0.9850    0.8446       400
   pituitary     0.9352    0.8300    0.8795       400

    accuracy                         0.7769      1600
   macro avg     0.8229    0.7769    0.7696      1600
weighted avg     0.8229    0.7769    0.7696      1600
```

### 6.3 Confusion matrix

| Aktual \ Prediksi | glioma | meningioma | notumor | pituitary | Jumlah salah |
|---|---|---|---|---|---|
| glioma | **192** | 137 | 63 | 8 | **208** |
| meningioma | 2 | **325** | 58 | 15 | **75** |
| notumor | 0 | 6 | **394** | 0 | **6** |
| pituitary | 0 | 50 | 18 | **332** | **68** |

![Confusion matrix](figures/03_confusion_matrix.png)

**Pembahasan:**

- Kesalahan sangat tidak merata: **glioma 208**, meningioma 75, pituitary 68, dan **notumor hanya 6**. Model praktis tidak pernah salah saat menyatakan "tidak ada tumor".
- Glioma adalah kelas tersulit: recall 0,4800 berarti lebih dari separuh glioma luput. Namun precision-nya 0,9897 — model **sangat yakin saat memprediksi glioma, hanya saja sering melewatkannya**.
- Dua pasangan paling tertukar: **glioma → meningioma** (137 kasus) dan **pituitary → meningioma** (50 kasus). Pola ini konsisten dengan kemiripan tekstur dan lokasi massa tumor pada MRI.
- Gap val accuracy 0,8402 vs test accuracy 0,7769 (6,3 poin) wajar untuk satu kali split, tetapi menunjukkan generalisasi belum optimal.

---

## 7. Analisis Prediksi Salah

![9 prediksi salah](figures/04_prediksi_salah.png)

Dari 357 kesalahan, sembilan contoh pertama yang ditampilkan **semuanya glioma** (pengambilan berurutan mengikuti urutan file Testing). Dua pola terlihat jelas:

1. **Enam dari sembilan contoh bukan tampilan axial** (sagittal/koronal). Ini mengisyaratkan model lebih banyak belajar dari ciri khas tampilan axial — masuk akal karena augmentasi yang dipakai hanya flip horizontal, rotasi kecil, dan zoom, yang tidak mengajarkan variasi bidang pemotongan.
2. Sisanya bergaris tepi tegas atau berbentuk kistik besar, sehingga secara visual menyerupai lesi perifer (ciri meningioma) atau jaringan normal (ciri "notumor") dan model memilih kelas tetangga.

Kesimpulan dari gambar ini: **kelemahan utama model terletak pada cakupan variasi citra, bukan pada arsitekturnya**.

---

## 8. Kesimpulan

1. Model Custom Mini-DenseNet 2D (152.232 parameter, dibuat dari nol tanpa pretrained) berhasil dilatih pada 4.480 gambar dan dievaluasi pada 1.600 gambar testing.
2. Hasil akhir: **test accuracy 77,69%**, test loss 0,8478, macro F1 0,7696 — jauh di atas baseline menebak kelas mayoritas (25%).
3. Model **sangat andal pada kelas `notumor`** (recall 0,9850, hanya 6 kesalahan) dan baik pada `pituitary` (f1 0,8795), tetapi **lemah pada `glioma`** (recall 0,4800) karena tertukar dengan `meningioma` dan `notumor`.
4. Penyebab belum optimalnya hasil adalah **validation loss yang berfluktuasi liar**, yang memicu penurunan learning rate terlalu awal sehingga bobot terbaik berhenti pada akurasi validasi 84,02%.
5. Dibanding literatur klasifikasi tumor otak yang umumnya ±90%, hasil 77,69% masih di bawah. Namun arsitektur ini terbukti berjalan penuh dari data mentah sampai model tersimpan, dan kesalahannya dapat dijelaskan secara domain — bukan acak.

---

## 9. Keterbatasan dan Saran Pengembangan

**Keterbatasan**

1. Resolusi 128×128 menghilangkan detail kecil MRI yang justru penting untuk membedakan glioma dan meningioma.
2. Model hanya 152 ribu parameter, kapasitasnya terbatas untuk 4 kelas medis yang tampak mirip.
3. `validation_split` TensorFlow tidak stratified (validasi 260–300 per kelas) dan hanya satu kali split tanpa cross-validation, sehingga tidak ada ukuran variasi antar-run.
4. Augmentasi tidak mencakup variasi bidang pemotongan (hanya flip horizontal, rotasi kecil, zoom), sehingga model kurang tahan terhadap perbedaan orientasi citra.
5. `ReduceLROnPlateau` memantau `val_loss` yang berisik, sehingga learning rate turun terlalu dini.

**Saran pengembangan**

1. Naikkan resolusi ke 224×224 dengan arsitektur yang sama.
2. Tambahkan `label_smoothing=0.1` dan pantau `val_accuracy` pada ReduceLROnPlateau agar kalibrasi lebih stabil.
3. Perbesar kapasitas: `growth_rate` 16 → 24 dan Dense 128 → 256 (parameter ±400 ribu).
4. Tambahkan `RandomRotation(0.2)` untuk menutup variasi tampilan sagittal/koronal.
5. Jalankan ulang dengan beberapa seed agar bisa dilaporkan rata-rata ± simpangan akurasi.

---

## 10. Lampiran

- Program utama: `tm-12-cnn-brain-tumor/cnn_brain_tumor.py` (jalankan: `python cnn_brain_tumor.py`)
- Versi Google Colab: `tm-12-cnn-brain-tumor/cnn_brain_tumor.ipynb` (16 cell, dataset diupload sebagai `archive.zip`)
- Gambar hasil: `figures/01_contoh_gambar.png`, `02_kurva_training.png`, `03_confusion_matrix.png`, `04_prediksi_salah.png`
- Model tersimpan: `brain_tumor_densenet.keras` (2.047 KB) dan `best_brain_tumor.keras`
- Dependensi: Python 3.10, TensorFlow 2.21, scikit-learn, seaborn, matplotlib (`pip install tensorflow scikit-learn seaborn`)
- Dataset: `dataset/archive/Training` (5.600 gambar) dan `dataset/archive/Testing` (1.600 gambar)
