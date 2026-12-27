"""FastAPI inference server wrapping models/predict.py for ShapeSense AI."""
from __future__ import annotations

import base64
import csv
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
WEB_DIST = ROOT / "web" / "dist"

for p in (str(ROOT), str(MODELS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.predict import load_model, predict_shape, prepare_image  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm the PyTorch model in memory once at container boot
    if (MODELS_DIR / "best_model.pth").is_file():
        load_model()
    yield


app = FastAPI(
    title="ShapeSense AI Inference API",
    description="Canonical PyTorch inference & 28x28 QuickDraw tensor X-Ray inspector.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Base64PredictRequest(BaseModel):
    image_base64: str


def _decode_data_url(data_url: str) -> bytes:
    payload = data_url.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}") from exc


def _run_canonical_inference(raw_bytes: bytes) -> dict:
    t0 = time.perf_counter()
    try:
        canvas_28 = prepare_image(raw_bytes)
        result = predict_shape(canvas_28)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts not found ({exc}). Complete Milestone 1 training/evaluation.",
        ) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    pixels = list(canvas_28.tobytes())
    active_pixels = sum(1 for px in pixels if px > 20)

    return {
        "engine": "pytorch-fastapi",
        "latency_ms": latency_ms,
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "scores": result["scores"],
        "tensor_28x28": pixels,
        "stats": {
            "active_pixels": active_pixels,
            "fill_ratio": round(active_pixels / 784.0, 4),
            "peak_intensity": max(pixels) if pixels else 0,
        },
    }


@app.get("/api/health")
def health() -> dict:
    weights_exist = (MODELS_DIR / "best_model.pth").is_file()
    config = {}
    classes = ["circle", "triangle", "square", "star", "hexagon"]
    metrics = {}

    if (MODELS_DIR / "config.json").is_file():
        config = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
    if (MODELS_DIR / "class_names.json").is_file():
        classes = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    if (RESULTS_DIR / "metrics.json").is_file():
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    if weights_exist:
        load_model()

    return {
        "status": "ok" if weights_exist else "missing_weights",
        "engine": "pytorch-fastapi",
        "model_loaded": weights_exist,
        "classes": classes,
        "config": config,
        "metrics": metrics,
    }


@app.get("/api/telemetry")
def telemetry() -> dict:
    metrics = {}
    config = {}
    per_class = []

    if (RESULTS_DIR / "metrics.json").is_file():
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    if (MODELS_DIR / "config.json").is_file():
        config = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
    if (RESULTS_DIR / "classification_report.csv").is_file():
        with (RESULTS_DIR / "classification_report.csv").open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                per_class.append(row)

    return {
        "metrics": metrics,
        "config": config,
        "classification_report": per_class,
    }


@app.post("/api/predict")
def predict_json(body: Base64PredictRequest) -> dict:
    raw_bytes = _decode_data_url(body.image_base64)
    return _run_canonical_inference(raw_bytes)


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return _run_canonical_inference(raw_bytes)


# Serve built React production bundle (web/dist) when deployed as a single Render Web Service
if (WEB_DIST / "index.html").is_file():
    if (WEB_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")
    if (WEB_DIST / "model").is_dir():
        app.mount("/model", StaticFiles(directory=str(WEB_DIST / "model")), name="model")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        candidate = (WEB_DIST / full_path).resolve()
        dist_root = WEB_DIST.resolve()
        if full_path and candidate.is_file() and dist_root in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
