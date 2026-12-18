"""
FastAPI backend for the food image verification system.

    uvicorn main:app --reload --port 8000

The pipeline is loaded once at startup and reused. All cleaning lives inside
the pipeline object, so this file contains no image processing at all — it
handles HTTP, validation and logging, nothing more.

Endpoints
    GET  /health          liveness + which model is loaded
    GET  /info            model version, calibration, training metrics
    POST /predict         one image  -> verdict + confidence + forensic + heatmap
    POST /predict/batch   up to 10 images
    GET  /cases           recent verifications (in-memory ring buffer)
    GET  /cases/export    the same, as CSV
"""
from __future__ import annotations

import csv
import io
import logging
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pipeline import FoodPipeline, PipelineError

BUNDLE = os.environ.get("MODEL_BUNDLE", "food_forensics_v1")
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "12")) * 1024 * 1024
MAX_BATCH = 10
ALLOWED = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").split(",")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("foodforensics")

pipeline: FoodPipeline | None = None
CASES: deque[dict[str, Any]] = deque(maxlen=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    try:
        pipeline = FoodPipeline.load(BUNDLE)
        log.info("loaded bundle %s: %s", BUNDLE, pipeline.info())
    except Exception as e:
        # start anyway so /health can report the problem instead of the process dying
        log.error("could not load bundle %s: %s", BUNDLE, e)
        pipeline = None
    yield


app = FastAPI(
    title="Food Image Verification API",
    description="Detects foreign objects composited into food photos for refund fraud.",
    version="1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_image(f: UploadFile) -> bytes:
    if f.content_type and f.content_type.lower() not in ALLOWED:
        raise HTTPException(415, f"unsupported type {f.content_type}; allowed: {sorted(ALLOWED)}")
    data = await f.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"file larger than {MAX_BYTES // 1024 // 1024} MB")
    return data


def _require_pipeline() -> FoodPipeline:
    if pipeline is None:
        raise HTTPException(503, f"model bundle '{BUNDLE}' is not loaded; check server logs")
    return pipeline


@app.get("/health")
def health():
    return {
        "status": "ok" if pipeline is not None else "model_not_loaded",
        "bundle": BUNDLE,
        "model_loaded": pipeline is not None,
        "cases_in_memory": len(CASES),
    }


@app.get("/info")
def info():
    return _require_pipeline().info()


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    heatmap: bool = Query(True, description="include the CAM overlay as a base64 PNG"),
):
    p = _require_pipeline()
    data = await _read_image(file)
    t0 = time.perf_counter()
    try:
        result = p.predict(data, heatmap=heatmap)
    except PipelineError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        log.exception("inference failed")
        raise HTTPException(500, f"inference failed: {e}") from e

    case = {
        "case_id": uuid.uuid4().hex[:12],
        "filename": file.filename,
        "size_bytes": len(data),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **result,
    }
    CASES.appendleft({k: v for k, v in case.items() if k != "heatmap"})
    log.info("%s %s conf=%.3f %.0fms", case["case_id"], result["verdict"],
             result["confidence"], (time.perf_counter() - t0) * 1000)
    return case


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...), heatmap: bool = Query(False)):
    p = _require_pipeline()
    if len(files) > MAX_BATCH:
        raise HTTPException(413, f"at most {MAX_BATCH} images per request")
    out = []
    for f in files:
        try:
            data = await _read_image(f)
            r = p.predict(data, heatmap=heatmap)
            row = {"case_id": uuid.uuid4().hex[:12], "filename": f.filename,
                   "timestamp": datetime.now(timezone.utc).isoformat(), **r}
            CASES.appendleft({k: v for k, v in row.items() if k != "heatmap"})
            out.append(row)
        except HTTPException as e:
            out.append({"filename": f.filename, "error": e.detail})
        except Exception as e:
            out.append({"filename": f.filename, "error": str(e)})
    return {"count": len(out), "results": out}


@app.get("/cases")
def cases(limit: int = Query(50, ge=1, le=500), verdict: str | None = None):
    rows = list(CASES)
    if verdict:
        rows = [r for r in rows if r.get("verdict") == verdict.upper()]
    return {"count": len(rows[:limit]), "total": len(CASES), "cases": rows[:limit]}


@app.get("/cases/export")
def export_cases():
    cols = ["case_id", "timestamp", "filename", "verdict", "confidence",
            "manipulation_probability", "action", "time_ms"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in CASES:
        w.writerow(r)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cases.csv"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
