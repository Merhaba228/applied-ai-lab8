import json

from demo import API, GRAFANA, PROM, fetch, monitor, reference, send, shifted, wait

ALERTMANAGER = "http://127.0.0.1:9093"


def firing(name):
    alerts = fetch(f"{PROM}/api/v1/alerts")["data"]["alerts"]
    sent = fetch(f"{ALERTMANAGER}/api/v2/alerts")
    return any(a["labels"]["alertname"] == name and a["state"] == "firing" for a in alerts) and any(
        a["labels"]["alertname"] == name and a["status"]["state"] == "active" for a in sent
    )


def label(rows, predictions, reversed_rule=False):
    return fetch(f"{API}/feedback", [
        {"request_id": prediction["request_id"],
         "target": int((row["pickup_hour"] < 12) != reversed_rule)}
        for row, prediction in zip(rows, predictions, strict=True)
    ])


def main():
    health = wait(lambda: fetch(f"{API}/health"), "API did not start")
    assert health["model_version"] == "lab4", "Use a fresh stack (docker compose down -v)."
    assert fetch(f"{API}/training")["status"] == "waiting"
    dashboard = wait(lambda: fetch(f"{GRAFANA}/api/dashboards/uid/taxi-monitor"), "Dashboard missing")
    assert len(dashboard["dashboard"]["panels"]) >= 8
    rows = reference()

    baseline = send(rows)
    normal = monitor(baseline[-1]["request_id"])
    assert normal["drift_count"] == 0, normal
    label(rows, baseline)

    current = monitor(send(shifted(rows))[-1]["request_id"])
    assert current["drift_count"] >= 2, current
    wait(lambda: firing("DataDrift"), "DataDrift alert did not fire")
    assert fetch(f"{API}/training")["status"] == "waiting"
    print("DataDrift fired; training is waiting for labels.", flush=True)

    concept_rows = send(rows)
    concept = monitor(concept_rows[-1]["request_id"])
    assert concept["drift_count"] == 0, concept
    labels = label(rows, concept_rows, reversed_rule=True)
    assert labels == {"matched": len(rows), "changed_ratio": 1.0}, labels
    wait(lambda: firing("ConceptDrift"), "ConceptDrift alert did not fire")

    def finished():
        result = fetch(f"{API}/training")
        return result if result["status"] != "waiting" else None

    training = wait(finished, "Alertmanager did not start training")
    assert training["status"] == "promoted", training
    assert training["f1_after"] > training["f1_before"]
    probe = next(row for row in rows if row["pickup_hour"] >= 12)
    result = fetch(f"{API}/predict", probe)
    assert result["model_version"] == training["model_version"]
    assert result["predicted_class"] == 1
    print(json.dumps({"normal": normal, "data_shift": current, "concept_inputs": concept,
                      "feedback": labels, "training": training, "probe": result}, indent=2))


if __name__ == "__main__":
    main()
