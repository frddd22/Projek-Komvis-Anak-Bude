"""
Training MobileNetV2 untuk klasifikasi kesegaran buah (Fresh / Rotten).

Struktur dataset 5 buah target (nama folder = nama kelas):
    dataset/freshness/train/<kelas>/*.jpg
    dataset/freshness/val/<kelas>/*.jpg
    dataset/freshness/test/<kelas>/*.jpg     <- terpisah dari training (NFR-07)

Kelas target (10 kelas):
    fresh_banana, rotten_banana, fresh_mango, rotten_mango,
    fresh_apple, rotten_apple, fresh_avocado, rotten_avocado,
    fresh_papaya, rotten_papaya

Jalankan:  python train_freshness.py
Output  :  models/freshness_classifier.keras, models/class_names.json,
           models/training_history.png, models/confusion_matrix.png,
           models/classification_report.txt
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "freshness")
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 8        # tahap 1: latih head saja
EPOCHS_FINE = 7        # tahap 2: fine-tuning
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)


def _has_class_images(split_dir):
    if not os.path.isdir(split_dir):
        return False
    return any(
        os.path.isdir(os.path.join(split_dir, d))
        for d in os.listdir(split_dir)
    )


for split_name in ("train", "val", "test"):
    if not _has_class_images(os.path.join(DATA_DIR, split_name)):
        raise SystemExit(
            f"[ERROR] Dataset tidak ditemukan di {os.path.join(DATA_DIR, split_name)}.\n"
            "Siapkan subfolder kelas seperti fresh_apple/, rotten_apple/, dll. terlebih dahulu."
        )


def load(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, split),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=shuffle,
        seed=SEED,
    )


train_ds = load("train", True)
val_ds = load("val", False)
test_ds = load("test", False)
class_names = train_ds.class_names
num_classes = len(class_names)
print("Kelas:", class_names)

with open(os.path.join(MODEL_DIR, "class_names.json"), "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# --- Model ---------------------------------------------------------------
augment = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(factor=0.15, value_range=(0, 255)),
        layers.RandomContrast(0.15),
    ],
    name="augmentation",
)

base = keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = keras.Input(shape=IMG_SIZE + (3,))        # piksel 0-255
x = augment(inputs)                                 # aktif hanya saat training
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)     # setara preprocess_input MobileNetV2
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs)

callbacks = [
    keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
    keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3, monitor="val_loss"),
]

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

# Fine-tuning: buka 30 layer terakhir MobileNetV2
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=callbacks)

model.save(os.path.join(MODEL_DIR, "freshness_classifier.keras"))
print("Model disimpan ke models/freshness_classifier.keras")

# --- Grafik training -----------------------------------------------------
acc = h1.history["accuracy"] + h2.history["accuracy"]
val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss = h1.history["loss"] + h2.history["loss"]
val_loss = h1.history["val_loss"] + h2.history["val_loss"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(acc, label="train"); ax[0].plot(val_acc, label="val"); ax[0].set_title("Accuracy"); ax[0].legend()
ax[1].plot(loss, label="train"); ax[1].plot(val_loss, label="val"); ax[1].set_title("Loss"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=150); plt.close()

# --- Evaluasi pada data test (terpisah dari training) ---------------------
y_true, y_pred = [], []
for images, labels in test_ds:
    probs = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(probs, axis=1))

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
summary = (
    f"Accuracy : {accuracy_score(y_true, y_pred):.4f}\n"
    f"Precision: {precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}\n"
    f"Recall   : {recall_score(y_true, y_pred, average='weighted', zero_division=0):.4f}\n"
    f"F1-Score : {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}\n\n"
)
print(summary + report)
with open(os.path.join(MODEL_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(summary + report)

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(max(6, num_classes), max(5, num_classes * 0.8)))
im = ax.imshow(cm, cmap="Greens")
ax.set_xticks(range(num_classes)); ax.set_yticks(range(num_classes))
ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title("Confusion Matrix")
plt.colorbar(im); plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
print("Selesai. Grafik & laporan ada di folder models/.")
