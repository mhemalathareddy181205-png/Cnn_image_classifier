"""Flask Web Studio for Program 3: Image Classification using CNN."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from src.cnn_model import load_trained_model, predict_image, train_and_evaluate
from src.dataset_utils import (
    extract_zip_dataset,
    inspect_dataset,
    load_and_preprocess_dataset,
    resolve_dataset_root,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_ZIP_PATH = DATASET_DIR / "cats_dogs_flowers.zip"
CUSTOM_ZIP_PATH = DATASET_DIR / "custom_uploaded.zip"
EXTRACT_DIR = DATASET_DIR / "extracted"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB max upload

_state_lock = threading.Lock()
_cached_model: Any = None
_cached_metadata: dict[str, Any] | None = None
_active_zip_path: Path = DEFAULT_ZIP_PATH
_training_status: dict[str, Any] = {
    "status": "idle",
    "current_epoch": 0,
    "total_epochs": 0,
    "epoch_history": [],
    "message": "Ready to train",
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _ensure_dataset_extracted() -> Path:
    """Ensure the active dataset zip is extracted and return the class root directory."""
    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        return extract_zip_dataset(_active_zip_path, EXTRACT_DIR)
    try:
        return resolve_dataset_root(EXTRACT_DIR)
    except ValueError:
        return extract_zip_dataset(_active_zip_path, EXTRACT_DIR)


def _get_metadata_from_disk() -> dict[str, Any] | None:
    meta_file = MODELS_DIR / "model_metadata.json"
    if not meta_file.exists():
        return None
    return json.loads(meta_file.read_text(encoding="utf-8"))


def _get_loaded_model() -> tuple[Any, dict[str, Any]]:
    global _cached_model, _cached_metadata
    with _state_lock:
        if _cached_model is not None and _cached_metadata is not None:
            return _cached_model, _cached_metadata
    model, metadata = load_trained_model(MODELS_DIR)
    with _state_lock:
        _cached_model = model
        _cached_metadata = metadata
    return model, metadata


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/state")
def api_state() -> Any:
    data_root = _ensure_dataset_extracted()
    dataset_info = inspect_dataset(data_root)
    metadata = _get_metadata_from_disk()

    with _state_lock:
        train_state = dict(_training_status)
        zip_name = _active_zip_path.name
        zip_size_kb = round(_active_zip_path.stat().st_size / 1024.0, 1) if _active_zip_path.exists() else 0.0

    return jsonify(
        {
            "dataset": dataset_info,
            "zip_file": {
                "name": zip_name,
                "size_kb": zip_size_kb,
                "is_default": _active_zip_path == DEFAULT_ZIP_PATH,
            },
            "model_ready": metadata is not None,
            "metadata": metadata,
            "training": train_state,
        }
    )


@app.route("/api/dataset/download")
def api_download_zip() -> Any:
    if not _active_zip_path.exists():
        return jsonify({"error": "Dataset zip file not found"}), 404
    return send_file(
        _active_zip_path,
        as_attachment=True,
        download_name=_active_zip_path.name,
        mimetype="application/zip",
    )


@app.route("/api/dataset/upload", methods=["POST"])
def api_upload_zip() -> Any:
    global _active_zip_path
    if "file" not in request.files:
        return jsonify({"error": "No ZIP file uploaded"}), 400
    uploaded = request.files["file"]
    if not uploaded.filename or not uploaded.filename.lower().endswith(".zip"):
        return jsonify({"error": "Please upload a valid .zip archive containing class folders"}), 400

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    uploaded.save(CUSTOM_ZIP_PATH)
    try:
        root = extract_zip_dataset(CUSTOM_ZIP_PATH, EXTRACT_DIR)
        info = inspect_dataset(root)
    except Exception as exc:
        # Roll back to default zip if invalid
        extract_zip_dataset(DEFAULT_ZIP_PATH, EXTRACT_DIR)
        _active_zip_path = DEFAULT_ZIP_PATH
        return jsonify({"error": f"Invalid dataset archive: {exc}"}), 400

    _active_zip_path = CUSTOM_ZIP_PATH
    return jsonify({"message": "Custom dataset loaded", "dataset": info})


@app.route("/api/dataset/reset", methods=["POST"])
def api_reset_dataset() -> Any:
    global _active_zip_path
    _active_zip_path = DEFAULT_ZIP_PATH
    root = extract_zip_dataset(DEFAULT_ZIP_PATH, EXTRACT_DIR)
    info = inspect_dataset(root)
    return jsonify({"message": "Restored default cats, dogs & flowers dataset", "dataset": info})


@app.route("/dataset_image/<path:filename>")
def serve_dataset_image(filename: str) -> Any:
    root = _ensure_dataset_extracted()
    return send_from_directory(root, filename)


@app.route("/outputs/<path:filename>")
def serve_output_plot(filename: str) -> Any:
    return send_from_directory(OUTPUTS_DIR, filename)


def _run_training_worker(
    img_size: int,
    test_size: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    global _cached_model, _cached_metadata
    try:
        with _state_lock:
            _training_status["message"] = "Loading & preprocessing images..."

        data_root = _ensure_dataset_extracted()
        bundle = load_and_preprocess_dataset(
            data_root,
            img_size=(img_size, img_size),
            test_size=test_size,
        )

        with _state_lock:
            _training_status["message"] = (
                f"Training CNN on {bundle.stats['train_count']} images "
                f"(validating on {bundle.stats['test_count']})..."
            )

        def on_epoch(epoch: int, total: int, logs: dict[str, float]) -> None:
            with _state_lock:
                _training_status["current_epoch"] = epoch
                _training_status["total_epochs"] = total
                _training_status["message"] = f"Epoch {epoch}/{total} completed"
                _training_status["epoch_history"].append(
                    {
                        "epoch": epoch,
                        "accuracy": round(logs.get("accuracy", 0.0), 4),
                        "val_accuracy": round(logs.get("val_accuracy", 0.0), 4),
                        "loss": round(logs.get("loss", 0.0), 4),
                        "val_loss": round(logs.get("val_loss", 0.0), 4),
                    }
                )

        metadata = train_and_evaluate(
            bundle=bundle,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            models_dir=MODELS_DIR,
            outputs_dir=OUTPUTS_DIR,
            on_epoch=on_epoch,
        )

        # Invalidate cached model so next prediction loads the freshly trained weights
        with _state_lock:
            _cached_model = None
            _cached_metadata = metadata
            _training_status["status"] = "completed"
            _training_status["message"] = (
                f"Training complete! Test Accuracy: {metadata['metrics']['test_accuracy']:.2f}%"
            )
            _training_status["finished_at"] = time.time()
    except Exception as exc:
        with _state_lock:
            _training_status["status"] = "error"
            _training_status["error"] = str(exc)
            _training_status["message"] = f"Training failed: {exc}"
            _training_status["finished_at"] = time.time()


@app.route("/api/train", methods=["POST"])
def api_train() -> Any:
    with _state_lock:
        if _training_status["status"] == "running":
            return jsonify({"error": "A training job is already in progress"}), 409

        payload = request.get_json(silent=True) or {}
        img_size = max(64, min(224, int(payload.get("img_size", 128))))
        test_size = max(0.1, min(0.4, float(payload.get("test_size", 0.2))))
        epochs = max(3, min(60, int(payload.get("epochs", 25))))
        batch_size = max(4, min(64, int(payload.get("batch_size", 16))))
        learning_rate = max(1e-5, min(1e-1, float(payload.get("learning_rate", 1e-3))))

        _training_status.update(
            {
                "status": "running",
                "current_epoch": 0,
                "total_epochs": epochs,
                "epoch_history": [],
                "message": "Initializing CNN training pipeline...",
                "error": None,
                "started_at": time.time(),
                "finished_at": None,
            }
        )

    thread = threading.Thread(
        target=_run_training_worker,
        args=(img_size, test_size, epochs, batch_size, learning_rate),
        daemon=True,
    )
    thread.start()
    return jsonify({"message": "Training started", "total_epochs": epochs})


@app.route("/api/train/status")
def api_train_status() -> Any:
    with _state_lock:
        return jsonify(dict(_training_status))


@app.route("/api/predict", methods=["POST"])
def api_predict() -> Any:
    try:
        model, metadata = _get_loaded_model()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400

    class_names = metadata["class_names"]
    img_size = tuple(int(x) for x in metadata.get("img_size", [128, 128]))

    if "file" in request.files and request.files["file"].filename:
        uploaded = request.files["file"]
        result = predict_image(model, class_names, uploaded.stream, img_size=img_size)
        result["source_name"] = secure_filename(uploaded.filename)
        return jsonify(result)

    payload = request.get_json(silent=True) or {}
    sample_path = payload.get("sample_path")
    if sample_path:
        data_root = _ensure_dataset_extracted()
        candidate = (data_root / sample_path).resolve()
        if not str(candidate).startswith(str(data_root.resolve())) or not candidate.is_file():
            return jsonify({"error": "Invalid sample image path"}), 400
        result = predict_image(model, class_names, candidate, img_size=img_size)
        result["source_name"] = sample_path
        return jsonify(result)

    return jsonify({"error": "Please upload an image or choose a sample test image"}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
