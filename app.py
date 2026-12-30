"""
Fruit Freshness Detection AI - Flask backend

Alur:
  Webcam / Unggah Gambar / Batch -> /api/predict -> YOLO (deteksi lokasi & jenis buah)
  -> crop bounding box -> MobileNetV2 (Fresh / Rotten) -> SQLite History -> Dashboard.
"""
import binascii
import base64
import csv
import io
import json
import os
import threading
import time
import uuid

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from database import (
    clear_inspections,
    delete_inspection,
    init_db,
    list_inspections,
    save_inspection,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
SAMPLES_DIR = os.path.join(BASE_DIR, "static", "samples")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(BASE_DIR, "inspections.db")

YOLO_PATH = os.path.join(MODEL_DIR, "fruit_detector.pt")
PRETRAINED_YOLO_PATH = os.path.join(MODEL_DIR, "pretrained_fruit_detector.pt")

CLF_PATH = os.path.join(MODEL_DIR, "freshness_classifier.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "class_names.json")
PRETRAINED_CLF_PATH = os.path.join(MODEL_DIR, "pretrained_freshness_mobilenetv2.pth")
REPORT_PATH = os.path.join(MODEL_DIR, "classification_report.txt")

IMG_SIZE = 224          # ukuran input MobileNetV2
MAX_IMAGE_SIDE = 1280   # batas sisi gambar setelah decode agar hemat memori
DEFAULT_YOLO_CONF = 0.35
YOLO_IOU = 0.50
MAX_DETECTIONS = 12     # batasi jumlah objek per frame agar tetap ringan
MAX_BATCH_FILES = 20

# 5 buah target proyek (urutan tampilan & konfigurasi data.yaml)
TARGET_FRUITS_ORDER = ["banana", "mango", "apple", "avocado", "papaya"]
TARGET_FRUITS = set(TARGET_FRUITS_ORDER)

# Daftar kelas non-sayur pada model YOLO pretrained 35 kelas (tetap disimpan untuk referensi alignment)
NON_FRUIT_CLASSES = {
    "beetroot",
    "bitter_gourd",
    "bottle_gourd",
    "cabbage",
    "capsicum",
    "carrot",
    "cauliflower",
    "chilli",
    "cucumber",
    "eggplant",
    "ginger",
    "maize",
    "okra",
    "onion",
    "peas",
    "potato",
    "radish",
    "turnip",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # maksimal 32 MB per permintaan (mendukung batch)

_init_lock = threading.Lock()
_infer_lock = threading.Lock()
_models_initialized = False

detector = None
detector_source = None
detector_classes = []

keras_classifier = None
torch_classifier = None
classifier_source = None
class_names = []
load_errors = []


def _load_torch_mobilenet(weights_path):
    """Muat model MobileNetV2 PyTorch (Fresh vs Rotten)."""
    import torch
    from torchvision import models

    model = models.mobilenet_v2(weights=None)
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(model.classifier[1].in_features, 2),
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def load_models():
    """Muat model deteksi & klasifikasi serta siapkan SQLite database."""
    global _models_initialized, detector, detector_source, detector_classes
    global keras_classifier, torch_classifier, classifier_source, class_names

    with _init_lock:
        if _models_initialized:
            return

        os.makedirs(UPLOADS_DIR, exist_ok=True)
        init_db(DB_PATH)
        load_errors.clear()

        # 1. Muat YOLO detector (prioritaskan model custom, lalu pretrained default)
        yolo_file = None
        if os.path.exists(YOLO_PATH):
            yolo_file = YOLO_PATH
            detector_source = "custom"
        elif os.path.exists(PRETRAINED_YOLO_PATH):
            yolo_file = PRETRAINED_YOLO_PATH
            detector_source = "pretrained"

        if yolo_file:
            try:
                from ultralytics import YOLO

                detector = YOLO(yolo_file)
                names = detector.names
                if isinstance(names, dict):
                    detector_classes = [names[k] for k in sorted(names.keys())]
                elif isinstance(names, list):
                    detector_classes = list(names)
                print(f"[OK] Model YOLO dimuat ({detector_source}): {os.path.basename(yolo_file)}")
            except Exception as exc:  # noqa: BLE001
                detector = None
                detector_source = None
                load_errors.append(f"Gagal memuat YOLO: {exc}")
        else:
            load_errors.append(
                "Model YOLO belum ditemukan (models/fruit_detector.pt). "
                "Aplikasi berjalan pada mode klasifikasi frame penuh."
            )

        # 2. Muat MobileNetV2 classifier (prioritaskan Keras custom, lalu PyTorch pretrained)
        if os.path.exists(CLF_PATH) and os.path.exists(CLASSES_PATH):
            try:
                from tensorflow import keras

                keras_classifier = keras.models.load_model(CLF_PATH)
                with open(CLASSES_PATH, "r", encoding="utf-8") as f:
                    class_names = json.load(f)
                classifier_source = "custom_keras"
                print("[OK] Model MobileNetV2 Keras kustom dimuat.")
            except Exception as exc:  # noqa: BLE001
                keras_classifier = None
                load_errors.append(f"Gagal memuat MobileNetV2 Keras: {exc}")

        if keras_classifier is None and os.path.exists(PRETRAINED_CLF_PATH):
            try:
                torch_classifier = _load_torch_mobilenet(PRETRAINED_CLF_PATH)
                class_names = ["fresh", "rotten"]
                classifier_source = "pretrained_mobilenetv2"
                print("[OK] Model MobileNetV2 pretrained dimuat.")
            except Exception as exc:  # noqa: BLE001
                torch_classifier = None
                load_errors.append(f"Gagal memuat MobileNetV2 pretrained: {exc}")

        if keras_classifier is None and torch_classifier is None:
            load_errors.append(
                "Model klasifikasi kesegaran belum tersedia. "
                "Jalankan train_freshness.py untuk menghasilkan models/freshness_classifier.keras."
            )

        _models_initialized = True


def parse_class(name):
    """'fresh_apple' -> ('Fresh', 'Apple'); 'rotten_banana' -> ('Rotten', 'Banana')."""
    low = name.lower().replace("-", "_").replace(" ", "_")
    if low.startswith("fresh"):
        status = "Fresh"
        fruit = low[5:].lstrip("_")
    elif (
        low.startswith("rotten")
        or low.startswith("rotting")
        or low.startswith("stale")
        or low.startswith("spoiled")
    ):
        status = "Rotten"
        for prefix in ("rotting", "rotten", "spoiled", "stale"):
            if low.startswith(prefix):
                fruit = low[len(prefix):].lstrip("_")
                break
        else:
            fruit = low
    else:
        status = "Unknown"
        fruit = low.split("_", 1)[1] if "_" in low else low
    fruit_label = fruit.replace("_", " ").title() if fruit else "Buah"
    return status, fruit_label


def quality_assessment(fresh_prob):
    """Konversi probabilitas segar menjadi grade A/B/C & kondisi 3 tingkat."""
    if fresh_prob >= 0.70:
        return "A", "Segar"
    if fresh_prob >= 0.40:
        return "B", "Kurang Segar"
    return "C", "Busuk"


def status_from_grade(grade):
    """Pemetaan konsisten antara Grade A/B/C dan status UI/statistik."""
    if grade == "A":
        return "Fresh"
    if grade == "B":
        return "Warning"
    return "Rotten"


def get_recommendation(grade):
    """Saran penanganan singkat berdasarkan tingkat kesegaran."""
    if grade == "A":
        return "Layak konsumsi; simpan di tempat sejuk & kering."
    if grade == "B":
        return "Sebaiknya segera dikonsumsi atau diolah."
    return "Pisahkan dari buah segar dan periksa kelayakan."


def _norm_fruit(name):
    return (name or "").strip().lower().replace("-", "_").replace(" ", "_")


def _class_alignment_info():
    """Hitung kecocokan 5 buah target terhadap detector YOLO dan classifier."""
    det_fruits = {
        _norm_fruit(c)
        for c in detector_classes
        if _norm_fruit(c) not in NON_FRUIT_CLASSES
    }
    clf_fruits = set()
    if keras_classifier is not None:
        for cname in class_names:
            _, fruit = parse_class(cname)
            clf_fruits.add(_norm_fruit(fruit))

    def fmt(s):
        return sorted(x.replace("_", " ").title() for x in s if x)

    target_status = []
    for key in TARGET_FRUITS_ORDER:
        in_det = key in det_fruits
        in_clf = (key in clf_fruits) if keras_classifier is not None else (torch_classifier is not None)
        target_status.append(
            {
                "key": key,
                "name": key.replace("_", " ").title(),
                "in_detector": in_det,
                "in_classifier": in_clf,
                "ready": in_det and in_clf,
            }
        )

    target_ready_count = sum(1 for item in target_status if item["ready"])
    target_det_ready = {k for k in TARGET_FRUITS if k in det_fruits}
    target_clf_ready = {k for k in TARGET_FRUITS if k in clf_fruits}

    return {
        "target_fruits": [x.replace("_", " ").title() for x in TARGET_FRUITS_ORDER],
        "target_status": target_status,
        "target_ready_count": target_ready_count,
        "target_total_count": len(TARGET_FRUITS_ORDER),
        "detector_fruit_count": len(det_fruits),
        "classifier_fruit_count": len(clf_fruits),
        "supported_fruits": fmt(target_det_ready & target_clf_ready),
        "classifier_only_fruits": fmt(target_clf_ready - target_det_ready),
        "detector_only_fruits": fmt(target_det_ready - target_clf_ready),
    }


def _parse_classification_report(report_text):
    """Ekstrak ringkasan metrik dan tabel per kelas dari classification_report.txt."""
    if not report_text:
        return None

    summary = {}
    rows = []
    aggregates = []
    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line and any(
            line.startswith(k) for k in ("Accuracy", "Precision", "Recall", "F1-Score")
        ):
            key, val = line.split(":", 1)
            try:
                summary[key.strip().lower().replace("-", "_")] = float(val.strip())
            except ValueError:
                pass
            continue
        parts = line.split()
        if len(parts) == 5 and parts[0] not in {"precision"}:
            try:
                rows.append(
                    {
                        "label": parts[0],
                        "precision": float(parts[1]),
                        "recall": float(parts[2]),
                        "f1_score": float(parts[3]),
                        "support": int(parts[4]),
                    }
                )
            except ValueError:
                pass
        elif len(parts) == 6 and parts[0] in {"macro", "weighted"} and parts[1] == "avg":
            try:
                aggregates.append(
                    {
                        "label": f"{parts[0]} avg",
                        "precision": float(parts[2]),
                        "recall": float(parts[3]),
                        "f1_score": float(parts[4]),
                        "support": int(parts[5]),
                    }
                )
            except ValueError:
                pass
        elif len(parts) == 3 and parts[0] == "accuracy":
            try:
                summary["support"] = int(parts[2])
            except ValueError:
                pass

    return {
        "summary": summary,
        "per_class": rows,
        "aggregates": aggregates,
    }


def classify_crop(crop_bgr, hint_fruit=None):
    """
    Klasifikasikan satu potongan buah.
    Return (status, fruit, confidence, fresh_prob, rotten_prob, supported_by_classifier).
    """
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    if keras_classifier is not None:
        # Normalisasi [-1, 1] sudah ada DI DALAM model Keras, kirim piksel 0-255.
        batch = np.expand_dims(rgb.astype("float32"), axis=0)
        probs = keras_classifier(batch, training=False).numpy()[0]

        matched_indices = []
        supported = True
        if hint_fruit:
            norm_hint = _norm_fruit(hint_fruit)
            for i, cname in enumerate(class_names):
                _, parsed_fruit = parse_class(cname)
                if _norm_fruit(parsed_fruit) == norm_hint:
                    matched_indices.append(i)
            supported = len(matched_indices) > 0

        if matched_indices:
            sub_probs = np.array([float(probs[i]) for i in matched_indices], dtype="float32")
            total_sub = float(sub_probs.sum())
            best_local = int(np.argmax(sub_probs))
            idx = matched_indices[best_local]
            conf = float(sub_probs[best_local] / total_sub) if total_sub > 0 else float(probs[idx])
            fresh_prob = float(
                sum(probs[i] for i in matched_indices if parse_class(class_names[i])[0] == "Fresh")
            )
            rotten_prob = float(
                sum(probs[i] for i in matched_indices if parse_class(class_names[i])[0] == "Rotten")
            )
            pair_sum = fresh_prob + rotten_prob
            if pair_sum > 0:
                fresh_prob /= pair_sum
                rotten_prob /= pair_sum
        else:
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            fresh_prob = float(
                sum(probs[i] for i, c in enumerate(class_names) if parse_class(c)[0] == "Fresh")
            )
            rotten_prob = float(
                sum(probs[i] for i, c in enumerate(class_names) if parse_class(c)[0] == "Rotten")
            )

        grade, _ = quality_assessment(fresh_prob)
        status = status_from_grade(grade)
        _, fruit = parse_class(class_names[idx])
        return status, fruit, conf, fresh_prob, rotten_prob, supported

    # PyTorch MobileNetV2 pretrained (0 = Fresh, 1 = Stale/Rotten)
    import torch

    arr = rgb.astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)

    with torch.no_grad():
        logits = torch_classifier(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    fresh_prob = float(probs[0])
    rotten_prob = float(probs[1])
    grade, _ = quality_assessment(fresh_prob)
    status = status_from_grade(grade)
    conf = max(fresh_prob, rotten_prob)
    return status, hint_fruit or "Buah", conf, fresh_prob, rotten_prob, True


def _resize_if_needed(frame, max_side=MAX_IMAGE_SIDE):
    """Perkecil gambar beresolusi terlalu besar agar inferensi cepat dan hemat RAM."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / float(max(h, w))
    return cv2.resize(
        frame,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def decode_base64_frame(data_url):
    """Ubah data URL base64 dari browser menjadi gambar OpenCV (BGR)."""
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Data gambar kosong.")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded, validate=True)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Format gambar tidak valid atau rusak.")
    return _resize_if_needed(frame)


def decode_uploaded_file(file_storage):
    """Ubah file upload multipart menjadi gambar OpenCV (BGR)."""
    raw = file_storage.read()
    if not raw:
        raise ValueError("File gambar kosong.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("File bukan gambar valid (gunakan JPG, PNG, atau WEBP).")
    return _resize_if_needed(frame)


def _clamp_conf(val):
    try:
        c = float(val)
    except (TypeError, ValueError):
        return DEFAULT_YOLO_CONF
    return max(0.15, min(0.90, c))


def _is_truthy(val, default=False):
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _save_snapshot(frame, detections):
    """Simpan thumbnail beranotasi ke folder uploads/ dan kembalikan nama filenya."""
    annotated = frame.copy()
    color_map = {
        "Fresh": (114, 209, 71),     # BGR hijau segar
        "Warning": (66, 185, 245),   # BGR kuning/amber
        "Rotten": (75, 109, 242),    # BGR merah koral
    }
    for idx, d in enumerate(detections, start=1):
        x1, y1, x2, y2 = d["box"]
        color = color_map.get(d["status"], (168, 189, 150))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"#{idx} {d['fruit']} (Grade {d['grade']})"
        cv2.putText(
            annotated,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    max_side = 640
    h, w = annotated.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        annotated = cv2.resize(annotated, (int(w * scale), int(h * scale)))

    fname = f"snap_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
    out_path = os.path.join(UPLOADS_DIR, fname)
    cv2.imwrite(out_path, annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return fname


def _run_inference(frame, *, conf_thresh, fallback_full, fruit_only):
    """Jalankan pipeline YOLO + MobileNetV2 khusus 5 buah target (atau semua jika filter dimatikan)."""
    t_start = time.perf_counter()
    h, w = frame.shape[:2]
    detections = []
    filtered_out = []
    used_mode = "yolo+mobilenet" if detector is not None else "classifier-only"

    with _infer_lock:
        if detector is not None:
            result = detector.predict(
                frame, conf=conf_thresh, iou=YOLO_IOU, verbose=False
            )[0]
            boxes = sorted(result.boxes, key=lambda b: float(b.conf[0]), reverse=True)
            for box in boxes:
                if len(detections) >= MAX_DETECTIONS:
                    break
                raw_label = result.names[int(box.cls[0])]
                norm_label = _norm_fruit(raw_label)
                yolo_label = raw_label.replace("_", " ").title()
                if fruit_only and norm_label not in TARGET_FRUITS:
                    if yolo_label not in filtered_out:
                        filtered_out.append(yolo_label)
                    continue

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue

                status_txt, clf_fruit, conf, f_prob, r_prob, supported = classify_crop(
                    frame[y1:y2, x1:x2], hint_fruit=yolo_label
                )
                grade, condition = quality_assessment(f_prob)
                det = {
                    "fruit": yolo_label,
                    "classifier_fruit": clf_fruit,
                    "supported_by_classifier": supported,
                    "status": status_txt,
                    "grade": grade,
                    "condition": condition,
                    "recommendation": get_recommendation(grade),
                    "confidence": round(conf, 4),
                    "fresh_prob": round(f_prob, 4),
                    "rotten_prob": round(r_prob, 4),
                    "detection_confidence": round(float(box.conf[0]), 4),
                    "box": [x1, y1, x2, y2],
                }
                if not supported:
                    det["note"] = (
                        f"'{yolo_label}' belum memiliki bobot khusus pada model kesegaran saat ini; "
                        "latih ulang dengan dataset 5 buah target untuk akurasi optimal."
                    )
                detections.append(det)

        # Jangan jalankan fallback full-frame jika YOLO sudah mendeteksi objek namun tersaring keluar dari 5 target
        should_fallback = (
            detector is None
            or (fallback_full and len(detections) == 0 and len(filtered_out) == 0)
        )
        if should_fallback:
            status_txt, clf_fruit, conf, f_prob, r_prob, supported = classify_crop(frame)
            norm_clf = _norm_fruit(clf_fruit)
            is_target = norm_clf in TARGET_FRUITS
            if fruit_only and not is_target:
                display_fruit = "Belum Dikenali"
                supported = False
                note = (
                    "Objek tidak cocok dengan kelas target yang sudah terlatih (Apel & Pisang). "
                    "Jika ini Mangga, Alpukat, atau Pepaya, latih ulang model dengan dataset 5 buah target."
                )
            else:
                display_fruit = clf_fruit
                note = None

            grade, condition = quality_assessment(f_prob)
            used_mode = "classifier-only" if detector is None else "full-frame-fallback"
            det = {
                "fruit": display_fruit,
                "classifier_fruit": clf_fruit,
                "supported_by_classifier": supported,
                "status": status_txt,
                "grade": grade,
                "condition": condition,
                "recommendation": get_recommendation(grade),
                "confidence": round(conf, 4),
                "fresh_prob": round(f_prob, 4),
                "rotten_prob": round(r_prob, 4),
                "detection_confidence": None,
                "box": [int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)],
            }
            if note:
                det["note"] = note
            detections.append(det)

    fresh = sum(1 for d in detections if d["status"] == "Fresh")
    warning = sum(1 for d in detections if d["status"] == "Warning")
    rotten = sum(1 for d in detections if d["status"] == "Rotten")
    total = len(detections)
    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "width": w,
        "height": h,
        "detections": detections,
        "filtered_out": filtered_out,
        "target_fruits": [x.replace("_", " ").title() for x in TARGET_FRUITS_ORDER],
        "stats": {
            "total": total,
            "fresh": fresh,
            "warning": warning,
            "rotten": rotten,
            "fresh_ratio": round((fresh / total) * 100, 1) if total > 0 else 0.0,
            "warning_ratio": round((warning / total) * 100, 1) if total > 0 else 0.0,
            "rotten_ratio": round((rotten / total) * 100, 1) if total > 0 else 0.0,
        },
        "mode": used_mode,
        "detector_source": detector_source,
        "classifier_source": classifier_source,
        "inference_ms": elapsed_ms,
    }


def _summarize_detections(detections):
    if not detections:
        return "Tidak ada buah terdeteksi"
    return ", ".join(f"{d['fruit']} ({d['condition']})" for d in detections[:4])


@app.before_request
def _ensure_ready():
    if not _models_initialized:
        load_models()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/model-artifacts/<path:filename>")
def model_artifact(filename):
    allowed = {"training_history.png", "confusion_matrix.png", "classification_report.txt"}
    if filename not in allowed or not os.path.exists(os.path.join(MODEL_DIR, filename)):
        return jsonify({"error": "Artefak evaluasi tidak ditemukan."}), 404
    return send_from_directory(MODEL_DIR, filename)


def _safe_csv_cell(value):
    """Cegah CSV formula injection di Excel / Spreadsheet."""
    text = str(value if value is not None else "")
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _remove_upload_file(filename):
    if not filename:
        return
    safe_name = os.path.basename(filename)
    if safe_name == ".gitkeep":
        return
    fpath = os.path.join(UPLOADS_DIR, safe_name)
    if os.path.isfile(fpath):
        os.remove(fpath)


@app.route("/api/status")
def status():
    load_models()
    alignment = _class_alignment_info()
    return jsonify(
        {
            "yolo_ready": detector is not None,
            "classifier_ready": (keras_classifier is not None) or (torch_classifier is not None),
            "detector_source": detector_source,
            "classifier_source": classifier_source,
            "detector_classes": detector_classes,
            "detector_class_count": len(detector_classes),
            "classifier_classes": class_names,
            "classifier_class_count": len(class_names),
            "classifier_fruit_count": alignment["classifier_fruit_count"],
            "target_fruits": alignment["target_fruits"],
            "target_status": alignment["target_status"],
            "target_ready_count": alignment["target_ready_count"],
            "target_total_count": alignment["target_total_count"],
            "has_metrics": os.path.exists(REPORT_PATH),
            "errors": load_errors,
        }
    )


@app.route("/api/metrics")
def metrics():
    """Tampilkan laporan evaluasi training model kustom (accuracy, precision, recall, F1)."""
    report_text = None
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report_text = f.read()

    parsed = _parse_classification_report(report_text)
    alignment = _class_alignment_info()

    return jsonify(
        {
            "available": report_text is not None,
            "detector_source": detector_source,
            "detector_class_count": len(detector_classes),
            "classifier_source": classifier_source,
            "class_count": len(class_names),
            "classes": class_names,
            "alignment": alignment,
            "parsed_report": parsed,
            "report": report_text,
            "training_history_url": (
                url_for("model_artifact", filename="training_history.png")
                if os.path.exists(os.path.join(MODEL_DIR, "training_history.png"))
                else None
            ),
            "confusion_matrix_url": (
                url_for("model_artifact", filename="confusion_matrix.png")
                if os.path.exists(os.path.join(MODEL_DIR, "confusion_matrix.png"))
                else None
            ),
        }
    )


@app.route("/api/samples")
def list_samples():
    """Daftar gambar contoh bawaan agar pengguna bisa menguji tanpa kamera."""
    items = []
    label_map = {
        "fresh_apple.jpg": ("Apel Segar", "Contoh buah segar"),
        "rotten_apple.jpg": ("Apel Busuk", "Contoh buah busuk"),
        "fresh_banana.png": ("Pisang Segar", "Contoh buah segar"),
        "rotten_banana.png": ("Pisang Busuk", "Contoh buah busuk"),
    }
    if os.path.isdir(SAMPLES_DIR):
        for fname in sorted(os.listdir(SAMPLES_DIR)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                title, desc = label_map.get(
                    fname, (os.path.splitext(fname)[0].replace("_", " ").title(), "Gambar contoh")
                )
                items.append(
                    {
                        "name": fname,
                        "title": title,
                        "description": desc,
                        "url": url_for("static", filename=f"samples/{fname}"),
                    }
                )
    return jsonify({"samples": items})


@app.route("/api/history", methods=["GET"])
def get_history():
    limit = min(200, max(1, request.args.get("limit", default=50, type=int)))
    items, totals = list_inspections(DB_PATH, limit=limit)
    for item in items:
        if item["filename"]:
            item["thumbnail_url"] = url_for("uploaded_file", filename=item["filename"])
        else:
            item["thumbnail_url"] = None
    return jsonify({"items": items, "totals": totals})


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
def delete_single_history(item_id):
    found, filename = delete_inspection(DB_PATH, item_id)
    if not found:
        return jsonify({"error": "Riwayat tidak ditemukan."}), 404
    _remove_upload_file(filename)
    return jsonify({"ok": True, "deleted_id": item_id})


@app.route("/api/history", methods=["DELETE"])
def delete_history():
    clear_inspections(DB_PATH)
    if os.path.isdir(UPLOADS_DIR):
        for fname in os.listdir(UPLOADS_DIR):
            _remove_upload_file(fname)
    return jsonify({"ok": True})


@app.route("/api/history/export")
def export_history():
    fmt = request.args.get("format", "json").lower()
    items, totals = list_inspections(DB_PATH, limit=500)
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "ID",
            "Waktu",
            "Sumber",
            "Total",
            "Segar (A)",
            "Kurang Segar (B)",
            "Busuk (C)",
            "Rasio Segar (%)",
            "Mode",
            "Ringkasan",
        ])
        for it in items:
            writer.writerow([
                it["id"],
                _safe_csv_cell(it["created_at"]),
                _safe_csv_cell(it["source"]),
                it["total"],
                it["fresh"],
                it.get("warning", 0),
                it["rotten"],
                it["fresh_ratio"],
                _safe_csv_cell(it["mode"]),
                _safe_csv_cell(it["summary"]),
            ])
        csv_bytes = buf.getvalue().encode("utf-8-sig")
        return Response(
            csv_bytes,
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=riwayat-deteksi-buah.csv"},
        )
    payload = json.dumps({"totals": totals, "items": items}, ensure_ascii=False, indent=2)
    return Response(
        payload,
        mimetype="application/json; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=riwayat-deteksi-buah.json"},
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    load_models()
    if keras_classifier is None and torch_classifier is None:
        return jsonify({"error": "Model klasifikasi belum siap. " + " ".join(load_errors)}), 503

    try:
        if "file" in request.files:
            frame = decode_uploaded_file(request.files["file"])
            conf_thresh = _clamp_conf(request.form.get("conf", DEFAULT_YOLO_CONF))
            fallback_full = _is_truthy(request.form.get("fallback_full_frame"), default=True)
            fruit_only = _is_truthy(request.form.get("fruit_only"), default=True)
            save_history = _is_truthy(request.form.get("save_history"), default=True)
            save_snap = _is_truthy(request.form.get("save_snapshot"), default=True)
            source = request.form.get("source") or "Unggahan"
        else:
            payload = request.get_json(silent=True) or {}
            if "image" not in payload:
                return jsonify({"error": "Frame gambar tidak ditemukan pada permintaan."}), 400
            frame = decode_base64_frame(payload["image"])
            conf_thresh = _clamp_conf(payload.get("conf", DEFAULT_YOLO_CONF))
            fallback_full = _is_truthy(payload.get("fallback_full_frame"), default=False)
            fruit_only = _is_truthy(payload.get("fruit_only"), default=True)
            save_history = _is_truthy(payload.get("save_history"), default=False)
            save_snap = _is_truthy(payload.get("save_snapshot"), default=False)
            source = payload.get("source") or "Kamera"
    except (ValueError, binascii.Error) as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        result = _run_inference(
            frame,
            conf_thresh=conf_thresh,
            fallback_full=fallback_full,
            fruit_only=fruit_only,
        )

        saved_id = None
        snapshot_url = None
        if save_history and result["detections"]:
            fname = _save_snapshot(frame, result["detections"]) if save_snap else None
            if fname:
                snapshot_url = url_for("uploaded_file", filename=fname)
            saved_id = save_inspection(
                DB_PATH,
                source=source,
                total=result["stats"]["total"],
                fresh=result["stats"]["fresh"],
                warning=result["stats"]["warning"],
                rotten=result["stats"]["rotten"],
                fresh_ratio=result["stats"]["fresh_ratio"],
                inference_ms=result["inference_ms"],
                mode=result["mode"],
                summary=_summarize_detections(result["detections"]),
                detections=result["detections"],
                filename=fname,
            )

        result["saved_id"] = saved_id
        result["snapshot_url"] = snapshot_url
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Proses prediksi gagal: {exc}"}), 500


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    """Analisis banyak gambar sekaligus (batch) dan simpan ringkasannya ke SQLite."""
    load_models()
    if keras_classifier is None and torch_classifier is None:
        return jsonify({"error": "Model klasifikasi belum siap. " + " ".join(load_errors)}), 503

    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"error": "Tidak ada file gambar yang diunggah."}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({"error": f"Maksimal {MAX_BATCH_FILES} gambar per batch."}), 400

    conf_thresh = _clamp_conf(request.form.get("conf", DEFAULT_YOLO_CONF))
    fallback_full = _is_truthy(request.form.get("fallback_full_frame"), default=True)
    fruit_only = _is_truthy(request.form.get("fruit_only"), default=True)

    results = []
    total_fruits = 0
    total_fresh = 0
    total_warning = 0
    total_rotten = 0
    failed_count = 0
    total_ms = 0.0
    thumb_filename = None

    for fs in files:
        fname = fs.filename or "gambar.jpg"
        try:
            frame = decode_uploaded_file(fs)
            res = _run_inference(
                frame,
                conf_thresh=conf_thresh,
                fallback_full=fallback_full,
                fruit_only=fruit_only,
            )
            if thumb_filename is None and res["detections"]:
                thumb_filename = _save_snapshot(frame, res["detections"])
            total_fruits += res["stats"]["total"]
            total_fresh += res["stats"]["fresh"]
            total_warning += res["stats"]["warning"]
            total_rotten += res["stats"]["rotten"]
            total_ms += res["inference_ms"]
            results.append({"filename": fname, "ok": True, **res})
        except Exception as exc:  # noqa: BLE001
            failed_count += 1
            results.append({"filename": fname, "ok": False, "error": str(exc)})

    fresh_ratio = round((total_fresh / total_fruits) * 100, 1) if total_fruits > 0 else 0.0
    warning_ratio = round((total_warning / total_fruits) * 100, 1) if total_fruits > 0 else 0.0
    rotten_ratio = round((total_rotten / total_fruits) * 100, 1) if total_fruits > 0 else 0.0
    batch_stats = {
        "total_images": len(files),
        "failed_images": failed_count,
        "total": total_fruits,
        "fresh": total_fresh,
        "warning": total_warning,
        "rotten": total_rotten,
        "fresh_ratio": fresh_ratio,
        "warning_ratio": warning_ratio,
        "rotten_ratio": rotten_ratio,
        "inference_ms": round(total_ms, 1),
    }

    if total_fruits > 0:
        parts = [f"{total_fresh} segar"]
        if total_warning > 0:
            parts.append(f"{total_warning} kurang segar")
        parts.append(f"{total_rotten} busuk")
        if failed_count > 0:
            parts.append(f"{failed_count} gagal")
        save_inspection(
            DB_PATH,
            source=f"Batch ({len(files)} foto)",
            total=total_fruits,
            fresh=total_fresh,
            warning=total_warning,
            rotten=total_rotten,
            fresh_ratio=fresh_ratio,
            inference_ms=batch_stats["inference_ms"],
            mode="batch",
            summary=f"{len(files)} foto • " + ", ".join(parts),
            detections=[d for r in results if r.get("ok") for d in r.get("detections", [])][:100],
            filename=thumb_filename,
        )

    return jsonify({"batch_stats": batch_stats, "items": results})


if __name__ == "__main__":
    load_models()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = _is_truthy(os.environ.get("FLASK_DEBUG"), default=False)

    if debug:
        app.run(host=host, port=port, debug=True, use_reloader=False)
    else:
        try:
            from waitress import serve

            print(f"[OK] Menjalankan server produksi Waitress di http://{host}:{port}")
            serve(app, host=host, port=port, threads=4)
        except ImportError:
            app.run(host=host, port=port, debug=False, use_reloader=False)
