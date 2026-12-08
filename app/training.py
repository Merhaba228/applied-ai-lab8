import json
import pickle
from threading import Lock

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from prometheus_client import Gauge
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from app.storage import FEATURES, STATE, WINDOW, database

router = APIRouter()
LOCK = Lock()
MIN_CHANGE = 0.3
MATCHED = Gauge("taxi_concept_matched", "Paired observations with the same input")
CHANGE = Gauge("taxi_concept_change_ratio", "Fraction of paired labels that changed")
TRAINING = Gauge("taxi_training_state", "0: waiting, 1: training, 2: promoted, 3: kept old model")
CANDIDATE = STATE / "active_model.pkl"
OUTCOME = STATE / "training_result.json"


class Observation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    request_id: int = Field(gt=0)
    target: int = Field(ge=0, le=1)


def labeled_windows(db):
    rows = db.execute(
        "SELECT id, features, target FROM requests ORDER BY id DESC LIMIT ?", (3 * WINDOW,),
    ).fetchall()
    current = rows[:WINDOW]
    older = [row for row in rows[WINDOW:] if row["target"] is not None][:WINDOW]
    if len(older) != WINDOW or len(current) != WINDOW or any(
        row["target"] is None for row in current
    ):
        return current, 0, 0.0
    previous = {row["features"]: row["target"] for row in older}
    pairs = [row for row in current if row["features"] in previous]
    changed = sum(row["target"] != previous[row["features"]] for row in pairs)
    return current, len(pairs), changed / len(pairs) if pairs else 0.0


@router.post("/feedback")
def feedback(observations: list[Observation]):
    if not 1 <= len(observations) <= WINDOW:
        raise HTTPException(422, f"Send 1 to {WINDOW} labels.")
    with LOCK, database() as db:
        for item in observations:
            row = db.execute("SELECT target FROM requests WHERE id = ?", (item.request_id,)).fetchone()
            if row is None:
                raise HTTPException(404, f"Unknown request {item.request_id}")
            if row["target"] not in (None, item.target):
                raise HTTPException(409, f"Request {item.request_id} already has another label")
            db.execute("UPDATE requests SET target = ? WHERE id = ?", (item.target, item.request_id))
        _, matched, changed = labeled_windows(db)
        MATCHED.set(matched)
        CHANGE.set(changed)
    return {"matched": matched, "changed_ratio": changed}


def restore_model(app):
    if CANDIDATE.exists():
        with CANDIDATE.open("rb") as file:
            saved = pickle.load(file)
        app.state.active = (saved["version"], saved["model"])
    TRAINING.set({"promoted": 2, "kept baseline": 3}.get(training_status()["status"], 0))


@router.get("/training")
def training_status():
    if OUTCOME.exists():
        return json.loads(OUTCOME.read_text(encoding="utf-8"))
    return {"status": "waiting"}


@router.post("/alerts", include_in_schema=False)
def handle_alert(payload: dict, request: Request):
    if not any(
        alert.get("status") == "firing" and alert.get("labels", {}).get("alertname") == "ConceptDrift"
        for alert in payload.get("alerts", [])
    ):
        return {"status": "ignored"}
    with LOCK:
        with database() as db:
            rows, matched, changed = labeled_windows(db)
        if matched < WINDOW or changed < MIN_CHANGE:
            return {"status": "no current concept drift"}
        last_id = rows[0]["id"]
        report = request.app.state.monitor.status
        if report.get("last_request_id") != last_id:
            raise HTTPException(503, "Drift report still processing the latest window")
        if report["drift_count"]:
            return {"status": "input drift present"}
        previous = training_status()
        if previous.get("last_request_id") == last_id:
            return previous

        X = pd.DataFrame([json.loads(row["features"]) for row in rows], columns=FEATURES)
        y = pd.Series([row["target"] for row in rows])
        if y.value_counts().size != 2 or y.value_counts().min() < 4:
            return {"status": "need more labels from both classes"}
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42,
        )
        TRAINING.set(1)
        old_version, old_model = request.app.state.active
        model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
        before = f1_score(y_test, old_model.predict(X_test), zero_division=0)
        after = f1_score(y_test, model.predict(X_test), zero_division=0)
        promoted = after > before and after >= 0.8
        version = f"ct-{last_id}" if promoted else old_version
        if promoted:
            temporary = CANDIDATE.with_suffix(".tmp")
            with temporary.open("wb") as file:
                pickle.dump({"version": version, "model": model}, file)
            temporary.replace(CANDIDATE)
            request.app.state.active = (version, model)
        result = {
            "status": "promoted" if promoted else "kept baseline",
            "trigger": "ConceptDrift",
            "last_request_id": last_id,
            "matched": matched,
            "changed_ratio": changed,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "f1_before": before,
            "f1_after": after,
            "model_version": version,
        }
        temporary = OUTCOME.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temporary.replace(OUTCOME)
        TRAINING.set(2 if promoted else 3)
        print(f"Continuous training: {result}", flush=True)
        return result
