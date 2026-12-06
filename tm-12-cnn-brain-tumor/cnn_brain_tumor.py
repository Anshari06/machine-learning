# ============================================================
# Tugas Klasifikasi Citra CNN - Brain Tumor MRI
# Nama    : Muhammad Anshari Shidqi (434241075)
# Dataset : Brain Tumor MRI Dataset (folder lokal dataset/archive, 4 kelas)
# Metode  : Custom Mini-DenseNet 2D, dibuat dari nol tanpa pretrained
# File    : cnn_brain_tumor.py
#
# Tanpa GPU cukup, tapi di CPU satu epoch sekitar 1,5-2 menit.
# Instalasi: pip install tensorflow scikit-learn seaborn
# ============================================================

import os
import sys
from pathlib import Path

# Redam warning oneDNN/absl agar konsol tidak penuh
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

# Agar aman mencetak karakter non-ASCII di konsol Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Bersihkan figure lama agar tidak tersisa gambar dari run sebelumnya
for old in FIG_DIR.glob("*.png"):
    old.unlink()

MODEL_PATH = BASE_DIR / "brain_tumor_densenet.keras"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
tf.keras.utils.set_random_seed(SEED)  # seed Python, NumPy, dan TensorFlow
sns.set_theme(style="whitegrid")


# ============================================================
# 1. CEK GPU
# ============================================================
print("=" * 60)
print("1. CEK GPU")
print("=" * 60)
print("TensorFlow :", tf.__version__)
gpu = tf.config.list_physical_devices("GPU")
print("GPU        :", gpu if gpu else "TIDAK ADA - training di CPU akan sangat lambat")


# ============================================================
# 2. AMBIL DATASET (FOLDER LOKAL)
# ============================================================
print("\n" + "=" * 60)
print("2. AMBIL DATASET (FOLDER LOKAL)")
print("=" * 60)

# Dataset yang sudah ada di repo: dataset/archive/Training dan dataset/archive/Testing
ROOT = BASE_DIR.parent / "dataset" / "archive"
assert (ROOT / "Training").is_dir(), f"Folder dataset tidak ditemukan: {ROOT}"

TRAIN_DIR = ROOT / "Training"
TEST_DIR = ROOT / "Testing"

print("Path dataset :", ROOT)

# Jumlah gambar per kelas di tiap split
for nama, folder in [("Training", TRAIN_DIR), ("Testing", TEST_DIR)]:
    isi = {d.name: len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
           for d in sorted(folder.iterdir()) if d.is_dir()}
    print(f"{nama:9s}: {isi}  total = {sum(isi.values())}")


# ============================================================
# 3. DATASET TRAIN & VALIDASI (80/20 DARI FOLDER TRAINING)
# ============================================================
print("\n" + "=" * 60)
print("3. DATASET TRAIN & VALIDASI (80/20)")
print("=" * 60)

# Folder Testing sengaja belum disentuh, hanya dipakai saat evaluasi akhir
train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int", shuffle=True)

val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int", shuffle=True)

CLASS_NAMES = train_ds_raw.class_names
print("Kelas :", CLASS_NAMES)


# ============================================================
# 4. PIPELINE: RESCALING 1/255, AUGMENTASI, CACHE, PREFETCH
# ============================================================
print("\n" + "=" * 60)
print("4. PIPELINE DATA")
print("=" * 60)

AUTOTUNE = tf.data.AUTOTUNE
rescale = tf.keras.layers.Rescaling(1.0 / 255)

# Augmentasi hanya untuk data train, tanpa vertical flip
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.03),
    tf.keras.layers.RandomZoom(0.1),
], name="augmentasi")


def prep_train(x, y):
    x = augment(rescale(x), training=True)  # augmentasi aktif hanya untuk data train
    return x, y


def prep_eval(x, y):
    return rescale(x), y


# cache dipasang sebelum augmentasi supaya augmentasi tetap acak di tiap epoch
train_ds_raw = train_ds_raw.cache()
val_ds_raw = val_ds_raw.cache()


def ambil_label(ds):
    return np.concatenate([y.numpy() for _, y in ds])


# label dibaca dari isi dataset (tf versi baru tidak punya atribut .classes)
label_train = ambil_label(train_ds_raw)
label_val = ambil_label(val_ds_raw)
n_train, n_val = len(label_train), len(label_val)

for nama, label in [("train", label_train), ("val", label_val)]:
    jumlah = np.bincount(label, minlength=len(CLASS_NAMES))
    print(f"{nama:5s}: {dict(zip(CLASS_NAMES, jumlah))}  total = {len(label)}")

train_ds = (train_ds_raw.shuffle(1000, seed=SEED)
            .map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))
val_ds = (val_ds_raw
          .map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))

for nama, ds in [("train", train_ds), ("val", val_ds)]:
    print(f"{nama:5s}: {tf.data.experimental.cardinality(ds).numpy()} batch")


# ============================================================
# 5. TAMPILKAN 9 CONTOH GAMBAR TRAIN
# ============================================================
print("\n" + "=" * 60)
print("5. CONTOH GAMBAR TRAINING")
print("=" * 60)

plt.figure(figsize=(9, 9))
for gambar, label in train_ds.take(1):
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(gambar[i].numpy())
        plt.title(CLASS_NAMES[int(label[i])])
        plt.axis("off")

plt.suptitle("Contoh gambar training (sudah diaugmentasi)")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_contoh_gambar.png", dpi=150)
plt.close()
print("Tersimpan:", FIG_DIR / "01_contoh_gambar.png")


# ============================================================
# 6. ARSITEKTUR CUSTOM MINI-DENSENET 2D
# ============================================================
print("\n" + "=" * 60)
print("6. ARSITEKTUR CUSTOM MINI-DENSENET 2D")
print("=" * 60)


def dense_block(x, n_layer=4, growth_rate=16, nama="dense"):
    for i in range(n_layer):
        y = tf.keras.layers.BatchNormalization(name=f"{nama}_bn{i}")(x)
        y = tf.keras.layers.ReLU(name=f"{nama}_relu{i}")(y)
        y = tf.keras.layers.Conv2D(growth_rate, 3, padding="same", name=f"{nama}_conv{i}")(y)
        # koneksi dense memakai Concat (bukan Add seperti ResNet)
        x = tf.keras.layers.Concatenate(name=f"{nama}_concat{i}")([x, y])
    return x


def transition(x, nama="trans"):
    filter_keluar = int(x.shape[-1]) // 2  # kompresi channel jadi setengah
    x = tf.keras.layers.BatchNormalization(name=f"{nama}_bn")(x)
    x = tf.keras.layers.ReLU(name=f"{nama}_relu")(x)
    x = tf.keras.layers.Conv2D(filter_keluar, 1, name=f"{nama}_conv1x1")(x)
    return tf.keras.layers.AveragePooling2D(2, name=f"{nama}_avgpool")(x)


masukan = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input_128x128x3")

x = tf.keras.layers.Conv2D(32, 3, padding="same", name="stem_conv")(masukan)
x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
x = tf.keras.layers.ReLU(name="stem_relu")(x)     # 128x128x32

x = dense_block(x, nama="dense1")                  # 128x128x96
x = transition(x, nama="trans1")                   # 64x64x48
x = dense_block(x, nama="dense2")                  # 64x64x112
x = transition(x, nama="trans2")                   # 32x32x56
x = dense_block(x, nama="dense3")                  # 32x32x120
x = transition(x, nama="trans3")                   # 16x16x60

x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
x = tf.keras.layers.Dense(128, activation="relu", name="fc_128")(x)
x = tf.keras.layers.Dropout(0.4, name="dropout_04")(x)
keluaran = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="prediksi")(x)

model = tf.keras.Model(masukan, keluaran, name="mini_densenet")
model.summary()


# ============================================================
# 7. COMPILE + CALLBACK
# ============================================================
print("\n" + "=" * 60)
print("7. COMPILE + CALLBACK")
print("=" * 60)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",  # cocok dengan label_mode="int"
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(
        str(BASE_DIR / "best_brain_tumor.keras"), monitor="val_accuracy",
        save_best_only=True, verbose=1),
]

print("Optimizer : Adam lr=1e-3")
print("Loss      : sparse_categorical_crossentropy")
print("Callback  : ReduceLROnPlateau, EarlyStopping, ModelCheckpoint")


# ============================================================
# 8. TRAINING (MAKSIMAL 25 EPOCH)
# ============================================================
print("\n" + "=" * 60)
print("8. TRAINING")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

epoch_terbaik = int(np.argmin(history.history["val_loss"])) + 1
print("Berhenti di epoch :", len(history.history["loss"]))
print("Epoch terbaik     :", epoch_terbaik)


# ============================================================
# 9. KURVA LOSS & ACCURACY
# ============================================================
print("\n" + "=" * 60)
print("9. KURVA LOSS & ACCURACY")
print("=" * 60)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].plot(history.history["loss"], label="train")
ax[0].plot(history.history["val_loss"], label="validation")
ax[0].axvline(epoch_terbaik - 1, color="gray", ls="--", label=f"terbaik (epoch {epoch_terbaik})")
ax[0].set_title("Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()

ax[1].plot(history.history["accuracy"], label="train")
ax[1].plot(history.history["val_accuracy"], label="validation")
ax[1].axvline(epoch_terbaik - 1, color="gray", ls="--", label=f"terbaik (epoch {epoch_terbaik})")
ax[1].set_title("Accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "02_kurva_training.png", dpi=150)
plt.close()
print("Tersimpan:", FIG_DIR / "02_kurva_training.png")


# ============================================================
# 10. EVALUASI AKHIR DI FOLDER TESTING
# ============================================================
print("\n" + "=" * 60)
print("10. EVALUASI DATA TESTING")
print("=" * 60)

test_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, shuffle=False, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
test_ds_raw = test_ds_raw.cache()  # sekali decode, dipakai ulang untuk label dan evaluasi

y_true = np.concatenate([y.numpy() for _, y in test_ds_raw])
test_paths = sorted(str(p) for p in TEST_DIR.glob("*/*.jpg"))
assert len(test_paths) == len(y_true), "jumlah file Testing tidak cocok dengan dataset"

test_ds = test_ds_raw.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test loss     : {test_loss:.4f}")
print(f"Test accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================
print("\n" + "=" * 60)
print("11. CONFUSION MATRIX")
print("=" * 60)

y_pred = np.argmax(model.predict(test_ds), axis=1)
cm = confusion_matrix(y_true, y_pred)
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Prediksi")
plt.ylabel("Label asli")
plt.title("Confusion Matrix - Data Testing")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_confusion_matrix.png", dpi=150)
plt.close()
print("Tersimpan:", FIG_DIR / "03_confusion_matrix.png")


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================
print("\n" + "=" * 60)
print("12. CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))


# ============================================================
# 13. CONTOH PREDIKSI SALAH
# ============================================================
print("\n" + "=" * 60)
print("13. CONTOH PREDIKSI SALAH")
print("=" * 60)

salah = np.where(y_true != y_pred)[0]
print(f"Jumlah prediksi salah: {len(salah)} dari {len(y_true)} gambar")

if len(salah) == 0:
    print("Tidak ada prediksi salah, jadi tidak ada gambar yang ditampilkan.")
else:
    plt.figure(figsize=(9, 9))
    for i, idx in enumerate(salah[:9]):
        gambar = tf.keras.utils.load_img(
            test_paths[idx], target_size=IMG_SIZE, color_mode="rgb")
        plt.subplot(3, 3, i + 1)
        plt.imshow(gambar)
        plt.title(f"Asli: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]}", fontsize=9)
        plt.axis("off")
    plt.suptitle("9 Prediksi Salah")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_prediksi_salah.png", dpi=150)
    plt.close()
    print("Tersimpan:", FIG_DIR / "04_prediksi_salah.png")


# ============================================================
# 14. SIMPAN MODEL AKHIR
# ============================================================
print("\n" + "=" * 60)
print("14. SIMPAN MODEL AKHIR")
print("=" * 60)

model.save(MODEL_PATH)
print(f"Model tersimpan di: {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1024:.0f} KB)")


# ============================================================
# 15. RINGKASAN ANGKA UNTUK LAPORAN
# ============================================================
print("\n" + "=" * 60)
print("15. RINGKASAN UNTUK LAPORAN")
print("=" * 60)

ringkasan = {
    "Arsitektur": model.name,
    "Jumlah parameter": model.count_params(),
    "Data train": n_train,
    "Data validasi": n_val,
    "Data testing": len(y_true),
    "Epoch maksimal": EPOCHS,
    "Epoch berhenti": len(history.history["loss"]),
    "Epoch terbaik": epoch_terbaik,
    "Test loss": round(float(test_loss), 4),
    "Test accuracy": round(float(test_acc), 4),
}

for kunci, nilai in ringkasan.items():
    print(f"{kunci:18s}: {nilai}")


# ============================================================
# 5 POIN YANG DICANTUMKAN DI LAPORAN
#   1. Dataset & pembagian data: jumlah gambar per kelas di tiap split,
#      plus catatan bahwa 80/20 tidak stratified (val 260-300 per kelas).
#   2. Arsitektur: tabel layer + model.summary() + alasan koneksi Concat
#      pada Dense Block dan growth rate 16 yang membuat parameter kecil.
#   3. Proses training: grafik loss/accuracy, epoch berhenti vs epoch
#      terbaik, dan bukti penurunan learning rate oleh ReduceLROnPlateau.
#   4. Hasil evaluasi: test loss & accuracy, confusion matrix, tabel
#      precision/recall/f1, dan pola kesalahan dari 9 prediksi salah.
#   5. Kesimpulan & keterbatasan: akurasi akhir, kelas dengan f1 terendah,
#      serta keterbatasan split tidak stratified dan resolusi 128x128.
# ============================================================
