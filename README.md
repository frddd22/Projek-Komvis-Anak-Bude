# Fruit Freshness Detection AI

Sistem deteksi jenis dan tingkat kesegaran buah secara real-time lewat webcam.
**YOLO** mendeteksi lokasi buah, **MobileNetV2** menilai Fresh / Rotten, **Flask** menyajikan dashboard web.

```
Webcam -> Browser -> Flask /api/predict -> YOLO -> crop bounding box -> MobileNetV2 -> Dashboard
```

## 1. Persiapan (Windows + VS Code)

Gunakan **Python 3.11 atau 3.13** (`requirements.txt` sudah disesuaikan untuk 3.13; butuh TensorFlow 2.20+ dan NumPy 2.x).

```powershell
cd FruitFreshnessDetection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Siapkan dataset

Dataset **tidak** disertakan (ukurannya besar). Unduh sendiri lalu letakkan sesuai struktur berikut.

### a. Dataset klasifikasi kesegaran -> `dataset/freshness/`

Projek ini difokuskan untuk **5 buah target**: **Pisang, Mangga, Apel, Alpukat, dan Pepaya** (10 kelas):

```
dataset/freshness/
  train/  fresh_banana/ rotten_banana/ fresh_mango/ rotten_mango/ fresh_apple/ rotten_apple/
          fresh_avocado/ rotten_avocado/ fresh_papaya/ rotten_papaya/
  val/    (10 kelas yang sama)
  test/   (10 kelas yang sama, TIDAK boleh sama dengan data train)
```

Cari di Kaggle dengan kata kunci "fruits fresh and rotten for classification" (atau "fresh and stale fruits").
Bagi data kira-kira 70% train, 15% val, 15% test.

### b. Dataset deteksi buah -> `dataset/detection/`

Format YOLO (gambar + file `.txt` anotasi bounding box):

```
dataset/detection/images/train|val/*.jpg
dataset/detection/labels/train|val/*.txt
dataset/detection/data.yaml      <- ubah daftar nama kelas sesuai dataset Anda
```

Bisa memakai dataset siap pakai dari Roboflow Universe (cari "fruit detection", ekspor format **YOLOv8**),
atau anotasi sendiri dengan Roboflow / LabelImg / CVAT.

## 3. Training model

```powershell
python train_freshness.py     # -> models/freshness_classifier.keras + class_names.json
python train_yolo.py          # -> models/fruit_detector.pt
```

`train_freshness.py` otomatis menyimpan **accuracy, precision, recall, F1-score, confusion matrix** dan grafik training
ke folder `models/` (untuk laporan). `train_yolo.py` menampilkan **mAP@0.5**, mAP@0.5:0.95, precision, dan recall;
grafik lengkapnya ada di `runs/fruit_detector/`.

> Tanpa GPU, training tetap bisa jalan tetapi lebih lambat. Untuk mempercepat, kurangi `EPOCHS` atau gunakan Google Colab
> lalu salin file model hasil training ke folder `models/`.

## 4. Jalankan aplikasi

```powershell
python app.py
```

Secara default aplikasi berjalan menggunakan server produksi **Waitress** di `http://127.0.0.1:5000` (untuk mode debug developer, set `$env:FLASK_DEBUG="1"`). Buka alamat tersebut di Google Chrome:
- **Kamera Real-Time**: tekan **Mulai Kamera**, izinkan webcam, simpan snapshot beranotasi, atau nyalakan filter **Hanya Buah**.
- **Unggah / Batch**: seret & lepas 1 atau hingga 20 foto sekaligus, atau klik salah satu **Contoh cepat**.
- **Riwayat DB & Evaluasi**: seluruh unggahan, batch, dan snapshot kamera tersimpan persisten di SQLite (`inspections.db`) dan dapat diekspor ke CSV / JSON. Klik **Evaluasi Model** di header untuk melihat laporan akurasi & *confusion matrix*.

## 5. Pengujian Otomatis

```powershell
pytest -v
```

## 6. Struktur proyek

| File / folder | Fungsi |
|---|---|
| `app.py` | Backend Flask/Waitress + pipeline YOLO -> MobileNetV2 + Batch & Metrics API |
| `database.py` | Penyimpanan riwayat inspeksi persisten (SQLite) dengan migrasi otomatis |
| `train_yolo.py` | Training dan evaluasi (mAP) YOLO |
| `train_freshness.py` | Training dan evaluasi MobileNetV2 (termasuk augmentasi pencahayaan) |
| `templates/index.html` | Halaman dashboard responsif + modal evaluasi & konfirmasi |
| `static/css/style.css` | Tema emerald gelap modern dengan sistem Grade A / B / C |
| `static/js/camera.js` | Webcam, unggah satuan/batch, bounding box 3-tingkat, analitik DB & suara |
| `tests/test_app.py` | Automated tests (`pytest`) untuk API, database, keamanan CSV, dan UI parity |
| `models/` | Hasil training (`.pt`, `.keras`, `.pth`, `class_names.json`, grafik & laporan) |

## 7. Pemetaan terhadap PRD

| Kebutuhan | Lokasi |
|---|---|
| FR-01 / FR-02 / FR-11 akses web, kamera, hentikan | `index.html`, `camera.js` |
| FR-03 frame berkala + timeout/backoff | `camera.js` (`INTERVAL_MS`) |
| FR-04 / FR-05 deteksi dan jenis buah | `app.py` (YOLO) |
| FR-06 Fresh / Kurang Segar / Rotten (Grade A/B/C) | `app.py` (`classify_crop`, `quality_assessment`) |
| FR-07 / FR-08 / FR-09 bounding box, confidence, daftar & saran | `camera.js` |
| FR-10 statistik & riwayat DB persisten | `app.py` (`stats`), `database.py`, `camera.js` |
| FR-12 / NFR-04 penanganan error & konfirmasi hapus | `app.py`, `camera.js` |
| NFR-07 evaluasi data test terpisah & keselarasan kelas | `train_freshness.py`, `/api/metrics` |

## 8. Suara hasil deteksi

Dashboard mengucapkan hasil dengan suara, misalnya "apel segar", "jeruk kurang segar", atau "pisang busuk", memakai Web Speech API bawaan Chrome
(tidak perlu install apa pun). Suara hanya keluar saat hasil berubah dan sudah stabil beberapa frame, jadi tidak berulang
terus. Matikan lewat toggle **Suara hasil** di bawah kamera. Terjemahan nama buah ada di `FRUIT_ID` pada `static/js/camera.js`;
tambahkan di sana jika kelas dataset Anda belum terdaftar.

## 9. Catatan model & deployment

- File model (`.pt`, `.pth`, `.keras`) dan database (`*.db`) tidak dimasukkan ke Git (`.gitignore`). Letakkan model hasil training atau pretrained fallback di folder `models/`.
- Paket `torch` dan `torchvision` terpasang otomatis sebagai dependensi `ultralytics` (digunakan juga jika model fallback PyTorch dimuat).
- Akses kamera dari perangkat lain melalui jaringan lokal (LAN) membutuhkan HTTPS karena kebijakan keamanan browser; untuk penggunaan lokal, buka `http://127.0.0.1:5000`.
- Pada modal **Evaluasi Model**, Anda dapat melihat **Accuracy, Precision, Recall, F1-Score**, **Confusion Matrix**, grafik *train vs val*, tabel metrik per kelas, serta daftar keselarasan kelas YOLO vs MobileNetV2.

## 10. Masalah umum

- **Kamera tidak muncul**: buka lewat `http://127.0.0.1:5000` (bukan file HTML langsung) dan izinkan kamera di Chrome.
- **Error TensorFlow / NumPy**: pastikan memakai virtual environment (`venv`) dan sudah menjalankan `pip install -r requirements.txt` di dalamnya.
- **Deteksi lambat**: gunakan `yolov8n`, perbesar `INTERVAL_MS` di `camera.js`, atau tutup aplikasi lain.
- **Buah di luar 5 target**: toggle **Hanya 5 Target** aktif secara default sehingga objek selain Pisang, Mangga, Apel, Alpukat, dan Pepaya disaring otomatis.
- **Status training 5 buah target**: pada bobot bawaan saat ini, **Pisang** & **Apel** sudah siap penuh (YOLOv8 + MobileNetV2), **Mangga** terdeteksi oleh YOLO pretrained namun belum ada di model kesegaran kustom, sedangkan **Alpukat** & **Pepaya** memerlukan dataset training lokal (`dataset/detection/` dan `dataset/freshness/`). Lihat tabel statusnya di modal **Evaluasi Model**.
