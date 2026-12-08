import argparse
import csv
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8000"
PROM = "http://127.0.0.1:9090"
GRAFANA = "http://127.0.0.1:3000"


def fetch(url, body=None, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=5) as r:
        return r.read() if raw else json.load(r)


def wait(check, description, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (OSError, URLError):
            pass
        time.sleep(1)
    raise TimeoutError(description)


def reference():
    with (ROOT / "data/reference.csv").open(newline="", encoding="utf-8") as file:
        return [
            {key: float(value) if key in {"pickup_longitude", "pickup_latitude"}
             else int(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def shifted(rows):
    return [{**row, "pickup_hour": 3, "pickup_longitude": -73.3} for row in rows]


def send(rows):
    return [fetch(f"{API}/predict", row) for row in rows]


def monitor(last_id):
    def check():
        report = fetch(f"{API}/monitor")
        return report if report.get("last_request_id") == last_id else None
    return wait(check, "Evidently did not analyze this window")


def prom_value(metric):
    response = fetch(f"{PROM}/api/v1/query?query={metric}")
    values = response["data"]["result"]
    return float(values[0]["value"][1]) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["normal", "shift", "verify"])
    args = parser.parse_args()
    wait(lambda: fetch(f"{API}/health"), "API did not start")
    rows = reference()
    if args.scenario != "verify":
        batch = shifted(rows) if args.scenario == "shift" else rows
        result = monitor(send(batch)[-1]["request_id"])
        print(json.dumps(result, indent=2))
        return

    dashboard = wait(lambda: fetch(f"{GRAFANA}/api/dashboards/uid/taxi-monitor"), "Dashboard missing")
    assert len(dashboard["dashboard"]["panels"]) >= 6
    normal = monitor(send(rows)[-1]["request_id"])
    assert normal["drift_count"] == 0, normal
    current = monitor(send(shifted(rows))[-1]["request_id"])
    assert current["drift_count"] >= 2, current
    assert current["features"]["pickup_hour"] >= 0.2
    assert current["features"]["pickup_longitude"] >= 0.2
    wait(lambda: prom_value("taxi_drift_columns") == current["drift_count"], "Prometheus lacks drift")
    assert len(fetch(f"{API}/report", raw=True)) > 1000
    assert fetch(f"{API}/logs?limit=1")[0]["id"] == current["last_request_id"]
    print(json.dumps({"normal": normal, "shift": current}, indent=2))
    print("Verified Grafana dashboard, Prometheus scrape, request log and Evidently report.")


if __name__ == "__main__":
    main()
