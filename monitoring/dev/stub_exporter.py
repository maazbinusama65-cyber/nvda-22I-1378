"""DEV STUB - not part of the product. Serves the spec metric names so monitoring can be tested without the app.

Control: POST /set?drift=1 | /set?dq=N (adds N validation failures) | /set?subfail=N (adds N submission failures)
"""
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

S = {"drift": 0, "dq": 0, "sub": 0, "pred": 0, "abst": 0, "promoted": 0, "rejected": 0, "failed": 0, "lat": []}
BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5]


def render() -> str:
    lat = S["lat"]
    out = [
        "# TYPE nvda_predictions_total counter",
        f'nvda_predictions_total{{status="PREDICTED"}} {S["pred"]}',
        f'nvda_predictions_total{{status="ABSTAINED"}} {S["abst"]}',
        "# TYPE nvda_data_validation_failures_total counter",
        f'nvda_data_validation_failures_total {S["dq"]}',
        "# TYPE nvda_drift_detected gauge",
        f'nvda_drift_detected {S["drift"]}',
        "# TYPE nvda_model_retrains_total counter",
        *[f'nvda_model_retrains_total{{outcome="{o}"}} {S[o]}' for o in ("promoted", "rejected", "failed")],
        "# TYPE nvda_submission_failures_total counter",
        f'nvda_submission_failures_total {S["sub"]}',
        "# TYPE nvda_prediction_latency_seconds histogram",
    ]
    out += [f'nvda_prediction_latency_seconds_bucket{{le="{b}"}} {sum(1 for x in lat if x <= b)}' for b in BUCKETS]
    out += [
        f'nvda_prediction_latency_seconds_bucket{{le="+Inf"}} {len(lat)}',
        f"nvda_prediction_latency_seconds_sum {sum(lat)}",
        f"nvda_prediction_latency_seconds_count {len(lat)}",
    ]
    return "\n".join(out) + "\n"


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/metrics":
            self._send(render())
        elif path == "/health":
            self._send('{"status":"ok","roll_no":"stub"}')
        else:
            self._send("stub", 404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/set":
            if "drift" in q:
                S["drift"] = int(q["drift"])
            if "dq" in q:
                S["dq"] += int(q["dq"])
            if "subfail" in q:
                S["sub"] += int(q["subfail"])
        self._send("ok")

    def log_message(self, *args) -> None:
        pass


def simulate() -> None:
    while True:
        time.sleep(2)
        S["pred" if random.random() > 0.15 else "abst"] += 1
        S["lat"].append(random.lognormvariate(-4, 0.6))
        if random.random() < 0.05:
            S[random.choice(["promoted", "rejected", "failed"])] += 1


if __name__ == "__main__":
    threading.Thread(target=simulate, daemon=True).start()
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
