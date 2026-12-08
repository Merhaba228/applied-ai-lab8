import json
import logging
import threading
from pathlib import Path

import pandas as pd
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from prometheus_client import Gauge

from app.storage import FEATURES, STATE, WINDOW, database

DRIFT = Gauge("taxi_drift_columns", "Number of features flagged by Evidently")
FLAG = Gauge("taxi_feature_drift", "Evidently drift flag", ["feature"])
SCORE = Gauge("taxi_feature_drift_score", "Evidently PSI", ["feature"])
WINDOW_ROWS = Gauge("taxi_window_rows", "Number of requests in the current window")
HOUR = Gauge("taxi_mean_pickup_hour", "Mean pickup hour", ["sample"])
LAST_ANALYSIS = Gauge("taxi_analysis_timestamp_seconds", "Time of last successful drift report")

ROOT = Path(__file__).resolve().parents[1]


class Monitor:
    def __init__(self):
        self.reference = pd.read_csv(ROOT / "data/reference.csv")[FEATURES]
        self.definition = DataDefinition(
            numerical_columns=["pickup_longitude", "pickup_latitude", "pickup_hour"],
            categorical_columns=["vendor_id", "passenger_count", "pickup_weekday"],
        )
        self.status = {"rows": 0, "drift_count": None, "features": {}}
        self.last_id = 0
        self.stop = threading.Event()
        HOUR.labels("reference").set(self.reference.pickup_hour.mean())

    def update(self):
        with database() as db:
            records = db.execute(
                "SELECT id, features FROM requests ORDER BY id DESC LIMIT ?", (WINDOW,),
            ).fetchall()
        WINDOW_ROWS.set(len(records))
        if len(records) < WINDOW:
            self.status = {**self.status, "rows": len(records)}
            return
        if records[0]["id"] == self.last_id:
            return

        current = pd.DataFrame([json.loads(r["features"]) for r in records])[FEATURES]
        report = Report([DataDriftPreset(method="psi", threshold=0.2)]).run(
            Dataset.from_pandas(current, data_definition=self.definition),
            Dataset.from_pandas(self.reference, data_definition=self.definition),
        )
        features = {}
        for item in report.dict()["metrics"]:
            cfg = item["config"]
            if "column" in cfg and cfg["column"] in FEATURES:
                features[cfg["column"]] = float(item["value"])
        if set(features) != set(FEATURES):
            raise RuntimeError(f"Evidently report missing feature scores: {list(features)}")

        count = sum(score >= 0.2 for score in features.values())
        temporary = STATE / "evidently.next.html"
        report.save_html(str(temporary))
        temporary.replace(STATE / "evidently.html")
        for feature, score in features.items():
            SCORE.labels(feature).set(score)
            FLAG.labels(feature).set(int(score >= 0.2))
        DRIFT.set(count)
        HOUR.labels("current").set(current.pickup_hour.mean())
        LAST_ANALYSIS.set_to_current_time()
        self.status = {
            "rows": len(current), "last_request_id": records[0]["id"],
            "drift_count": count, "features": features,
        }
        self.last_id = records[0]["id"]

    def loop(self):
        while not self.stop.is_set():
            try:
                self.update()
            except Exception:
                logging.exception("Drift report failed")
            self.stop.wait(2)
