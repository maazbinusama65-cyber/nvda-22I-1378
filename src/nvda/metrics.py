"""Prometheus metrics with the exact names the lab requires; all render before the first event."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

PREDICTION_STATUSES = ("PREDICTED", "ABSTAINED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.predictions_total = Counter(
            "nvda_predictions_total", "Accepted prediction records", ["status"], registry=self.registry
        )
        self.validation_failures_total = Counter(
            "nvda_data_validation_failures_total", "Snapshots with validation errors", registry=self.registry
        )
        self.drift_detected = Gauge("nvda_drift_detected", "1 if drift is currently detected", registry=self.registry)
        self.retrains_total = Counter(
            "nvda_model_retrains_total", "Retraining outcomes", ["outcome"], registry=self.registry
        )
        self.prediction_latency = Histogram(
            "nvda_prediction_latency_seconds", "Event processing duration", buckets=LATENCY_BUCKETS, registry=self.registry
        )
        self.submission_failures_total = Counter(
            "nvda_submission_failures_total", "Prediction submissions that failed", registry=self.registry
        )
        for status in PREDICTION_STATUSES:
            self.predictions_total.labels(status=status)
        for outcome in RETRAIN_OUTCOMES:
            self.retrains_total.labels(outcome=outcome)
        self.drift_detected.set(0)

    def render(self) -> bytes:
        return generate_latest(self.registry)
