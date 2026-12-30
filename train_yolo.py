"""
Training YOLO untuk mendeteksi buah (lokasi + jenis).

Dataset format YOLO (anotasi bounding box):
    dataset/detection/images/train/*.jpg   dataset/detection/labels/train/*.txt
    dataset/detection/images/val/*.jpg     dataset/detection/labels/val/*.txt
    dataset/detection/data.yaml            <- daftar nama kelas (sesuaikan!)

Jalankan:  python train_yolo.py
Output  :  models/fruit_detector.pt  + metrik mAP di terminal / runs/
"""
import os
import shutil

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(BASE_DIR, "dataset", "detection", "data.yaml")
EPOCHS = 50
IMG_SIZE = 640
BATCH = 16

train_img_dir = os.path.join(BASE_DIR, "dataset", "detection", "images", "train")
has_images = os.path.isdir(train_img_dir) and any(
    f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    for f in os.listdir(train_img_dir)
)
if not has_images:
    raise SystemExit(
        f"[ERROR] Gambar training YOLO belum ada di {train_img_dir}.\n"
        "Tambahkan gambar + label .txt format YOLOv8 sebelum menjalankan train_yolo.py."
    )

# yolov8n = paling ringan, cocok untuk webcam laptop tanpa GPU.
model = YOLO("yolov8n.pt")

model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    project=os.path.join(BASE_DIR, "runs"),
    name="fruit_detector",
    exist_ok=True,
    patience=15,
)

# Evaluasi pada data validation -> mAP (PRD bagian 6.4)
metrics = model.val()
print(f"mAP@0.5      : {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")
print(f"Precision    : {metrics.box.mp:.4f}")
print(f"Recall       : {metrics.box.mr:.4f}")

best = os.path.join(BASE_DIR, "runs", "fruit_detector", "weights", "best.pt")
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)
shutil.copy(best, os.path.join(models_dir, "fruit_detector.pt"))
print("Model disalin ke models/fruit_detector.pt")
