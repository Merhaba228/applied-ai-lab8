import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from app.monitor import Monitor
from app.storage import FEATURES, STATE, database, initialize

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "model/taxi_model.pkl"
REQUESTS = Counter("taxi_inference_requests", "Successful predictions", ["predicted_class"])
LATENCY = Histogram("taxi_inference_seconds", "Prediction and log write duration")


class Trip(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    vendor_id: int = Field(ge=1, le=2)
    passenger_count: int = Field(ge=1, le=6)
    pickup_longitude: float = Field(ge=-75, le=-72)
    pickup_latitude: float = Field(ge=39, le=42)
    pickup_hour: int = Field(ge=0, le=23)
    pickup_weekday: int = Field(ge=0, le=6)


@asynccontextmanager
async def lifespan(app):
    initialize()
    with BASELINE.open("rb") as file:
        model = pickle.load(file)
    model.named_steps["randomforestclassifier"].n_jobs = 1
    app.state.active = ("lab4", model)
    if os.environ.get("TRAINING_ENABLED") == "1":
        from app.training import restore_model

        restore_model(app)
    app.state.monitor = Monitor()
    thread = Thread(target=app.state.monitor.loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        app.state.monitor.stop.set()
        thread.join(timeout=5)


app = FastAPI(title="NYC Taxi · мониторинг инференса", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.active[0]}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitor")
def monitoring(request: Request):
    return request.app.state.monitor.status


@app.get("/report", include_in_schema=False)
def report():
    path = STATE / "evidently.html"
    if not path.exists():
        raise HTTPException(404, "Wait until the first full window is analyzed.")
    return FileResponse(path, media_type="text/html")


@app.get("/logs")
def logs(limit: int = 5):
    with database() as db:
        rows = db.execute(
            "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (max(1, min(50, limit)),),
        ).fetchall()
    return [{**dict(row), "features": json.loads(row["features"])} for row in rows]


@app.post("/predict")
def predict(trip: Trip, request: Request):
    data = trip.model_dump()
    version, model = request.app.state.active
    with LATENCY.time():
        features = pd.DataFrame([data], columns=FEATURES)
        probability = float(model.predict_proba(features)[0, 1])
        predicted = int(probability > 0.5)
        with database() as db:
            cursor = db.execute(
                """INSERT INTO requests (features, prediction, probability, model_version)
                   VALUES (?, ?, ?, ?)""",
                (json.dumps(data, sort_keys=True), predicted, probability, version),
            )
        REQUESTS.labels(str(predicted)).inc()
    return {
        "request_id": cursor.lastrowid,
        "predicted_class": predicted,
        "long_trip_probability": probability,
        "model_version": version,
    }


if os.environ.get("TRAINING_ENABLED") == "1":
    from app.training import router

    app.include_router(router)
