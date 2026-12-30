"""Automated integration & unit tests for Fruit Freshness Detection AI."""
import base64
import io
import os
import re

import pytest

import app as flask_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_inspections.db")
    upload_dir = str(tmp_path / "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    monkeypatch.setattr(flask_app, "DB_PATH", db_file)
    monkeypatch.setattr(flask_app, "UPLOADS_DIR", upload_dir)
    flask_app.load_models()
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_parse_class():
    assert flask_app.parse_class("fresh_apple") == ("Fresh", "Apple")
    assert flask_app.parse_class("rotten_banana") == ("Rotten", "Banana")
    assert flask_app.parse_class("stale_orange") == ("Rotten", "Orange")
    assert flask_app.parse_class("fresh-green-orange") == ("Fresh", "Green Orange")


def test_quality_assessment_and_status_consistency():
    assert flask_app.quality_assessment(0.95) == ("A", "Segar")
    assert flask_app.quality_assessment(0.55) == ("B", "Kurang Segar")
    assert flask_app.quality_assessment(0.15) == ("C", "Busuk")

    assert flask_app.status_from_grade("A") == "Fresh"
    assert flask_app.status_from_grade("B") == "Warning"
    assert flask_app.status_from_grade("C") == "Rotten"

    assert flask_app._safe_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert flask_app._safe_csv_cell("Apel Segar") == "Apel Segar"


def test_dom_id_parity(client):
    html = client.get("/").get_data(as_text=True)
    js_path = os.path.join(flask_app.BASE_DIR, "static", "js", "camera.js")
    with open(js_path, "r", encoding="utf-8") as f:
        js_text = f.read()

    ids_in_js = set(re.findall(r'document\.getElementById\(["\']([^"\']+)["\']\)', js_text))
    ids_in_html = set(re.findall(r'\bid=["\']([^"\']+)["\']', html))
    missing = ids_in_js - ids_in_html
    assert not missing, f"Missing DOM IDs in index.html: {missing}"


def test_status_samples_and_metrics(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["yolo_ready"] is True
    assert data["classifier_ready"] is True
    assert data["detector_class_count"] == len(data["detector_classes"])
    assert data["classifier_class_count"] == len(data["classifier_classes"])
    assert data["classifier_fruit_count"] == 8
    assert data["target_total_count"] == 5
    assert data["target_fruits"] == ["Banana", "Mango", "Apple", "Avocado", "Papaya"]
    assert len(data["target_status"]) == 5
    status_by_key = {item["key"]: item for item in data["target_status"]}
    assert status_by_key["apple"]["ready"] is True
    assert status_by_key["banana"]["ready"] is True
    assert status_by_key["mango"]["in_detector"] is True
    assert status_by_key["mango"]["in_classifier"] is False
    assert status_by_key["avocado"]["ready"] is False
    assert status_by_key["papaya"]["ready"] is False
    assert data["errors"] == []

    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    samples = samples_res.get_json()["samples"]
    assert len(samples) >= 4

    metrics_res = client.get("/api/metrics")
    assert metrics_res.status_code == 200
    metrics = metrics_res.get_json()
    assert metrics["available"] is True
    assert metrics["classifier_source"] == "custom_keras"
    assert metrics["class_count"] == 16
    assert metrics["parsed_report"]["summary"]["accuracy"] > 0.9
    assert len(metrics["parsed_report"]["per_class"]) == 16
    assert "supported_fruits" in metrics["alignment"]
    assert len(metrics["alignment"]["target_status"]) == 5
    assert metrics["training_history_url"] is not None
    assert metrics["confusion_matrix_url"] is not None


def test_target_fruit_filter_blocks_non_target_without_fallback(client, monkeypatch):
    import numpy as np

    class _FakeTensor:
        def __init__(self, vals):
            self._vals = vals
        def tolist(self):
            return self._vals

    class _FakeBox:
        def __init__(self, cls_idx, conf, xyxy):
            self.cls = [cls_idx]
            self.conf = [conf]
            self.xyxy = [_FakeTensor(xyxy)]

    class _FakeResult:
        def __init__(self):
            self.names = {0: "Orange", 1: "Apple"}
            self.boxes = [_FakeBox(0, 0.9, [10, 10, 120, 120])]

    class _FakeDetector:
        def predict(self, *args, **kwargs):
            return [_FakeResult()]

    monkeypatch.setattr(flask_app, "detector", _FakeDetector())
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    res = flask_app._run_inference(
        frame, conf_thresh=0.35, fallback_full=True, fruit_only=True
    )
    assert res["detections"] == []
    assert res["filtered_out"] == ["Orange"]


def test_predict_upload_history_export_and_single_delete(client):
    sample_path = os.path.join(flask_app.SAMPLES_DIR, "rotten_banana.png")
    with open(sample_path, "rb") as f:
        res = client.post(
            "/api/predict",
            data={"file": (f, "rotten_banana.png"), "conf": "0.35"},
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    data = res.get_json()
    assert data["stats"]["total"] >= 1
    assert data["stats"]["rotten"] >= 1
    assert "warning" in data["stats"]
    assert data["saved_id"] is not None
    det = data["detections"][0]
    assert det["grade"] in {"A", "B", "C"}
    assert "recommendation" in det
    assert "supported_by_classifier" in det

    # Single upload saves thumbnail file
    saved_id = data["saved_id"]
    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    hist = hist_res.get_json()
    assert hist["totals"]["total_inspections"] == 1
    assert "total_warning" in hist["totals"]
    snap_name = hist["items"][0]["filename"]
    assert snap_name is not None
    assert os.path.isfile(os.path.join(flask_app.UPLOADS_DIR, snap_name))

    csv_res = client.get("/api/history/export?format=csv")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type
    assert "Kurang Segar (B)" in csv_res.get_data(as_text=True)

    json_res = client.get("/api/history/export?format=json")
    assert json_res.status_code == 200
    assert json_res.get_json()["totals"]["total_inspections"] == 1

    # Delete single history item also deletes snapshot file
    del_one = client.delete(f"/api/history/{saved_id}")
    assert del_one.status_code == 200
    assert not os.path.exists(os.path.join(flask_app.UPLOADS_DIR, snap_name))
    assert client.get("/api/history").get_json()["totals"]["total_inspections"] == 0

    # Deleting non-existent item returns 404
    assert client.delete(f"/api/history/{saved_id}").status_code == 404


def test_predict_batch_and_error_cases(client):
    p1 = os.path.join(flask_app.SAMPLES_DIR, "fresh_banana.png")
    p2 = os.path.join(flask_app.SAMPLES_DIR, "rotten_banana.png")
    with open(p1, "rb") as f1, open(p2, "rb") as f2:
        res = client.post(
            "/api/predict/batch",
            data={
                "files": [
                    (f1, "fresh_banana.png"),
                    (f2, "rotten_banana.png"),
                    (io.BytesIO(b"not-an-image"), "corrupt.jpg"),
                ],
                "conf": "0.35",
            },
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    data = res.get_json()
    assert data["batch_stats"]["total_images"] == 3
    assert data["batch_stats"]["failed_images"] == 1
    assert data["batch_stats"]["fresh"] >= 1
    assert data["batch_stats"]["rotten"] >= 1
    assert data["items"][2]["ok"] is False

    # Batch history entry should have thumbnail preview
    hist = client.get("/api/history").get_json()
    assert hist["items"][0]["filename"] is not None

    # Clear all removes DB and uploaded files
    del_all = client.delete("/api/history")
    assert del_all.status_code == 200
    assert client.get("/api/history").get_json()["totals"]["total_inspections"] == 0
    remaining = [f for f in os.listdir(flask_app.UPLOADS_DIR) if f != ".gitkeep"]
    assert remaining == []

    # Exceeding MAX_BATCH_FILES returns 400
    too_many = [(io.BytesIO(b"x"), f"f{i}.jpg") for i in range(flask_app.MAX_BATCH_FILES + 1)]
    over_res = client.post(
        "/api/predict/batch",
        data={"files": too_many},
        content_type="multipart/form-data",
    )
    assert over_res.status_code == 400


def test_predict_base64_and_invalid_input(client):
    sample_path = os.path.join(flask_app.SAMPLES_DIR, "fresh_banana.png")
    with open(sample_path, "rb") as f:
        b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

    res = client.post("/api/predict", json={"image": b64, "conf": 0.35, "save_history": False})
    assert res.status_code == 200
    assert res.get_json()["stats"]["fresh"] >= 1

    bad_res = client.post("/api/predict", json={"image": "invalid-base64!!!"})
    assert bad_res.status_code == 400

    empty_res = client.post("/api/predict", json={})
    assert empty_res.status_code == 400
