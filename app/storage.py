import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

FEATURES = [
    "vendor_id", "passenger_count", "pickup_longitude", "pickup_latitude",
    "pickup_hour", "pickup_weekday",
]
WINDOW = 240
STATE = Path(os.environ.get("STATE_DIR", "state"))


@contextmanager
def database():
    connection = sqlite3.connect(STATE / "inference.sqlite3", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize():
    STATE.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY,
                received_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                features TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                model_version TEXT NOT NULL,
                target INTEGER
            )
        """)
