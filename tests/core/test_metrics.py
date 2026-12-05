from nvda.metrics import Metrics


def test_all_names_render_before_first_event():
    text = Metrics().render().decode()
    for name in ('nvda_predictions_total{status="PREDICTED"}', 'nvda_predictions_total{status="ABSTAINED"}',
                 "nvda_data_validation_failures_total", "nvda_drift_detected 0.0",
                 'nvda_model_retrains_total{outcome="promoted"}', 'nvda_model_retrains_total{outcome="rejected"}',
                 'nvda_model_retrains_total{outcome="failed"}', "nvda_prediction_latency_seconds_bucket",
                 "nvda_submission_failures_total"):
        assert name in text, name


def test_registries_are_independent():
    a, b = Metrics(), Metrics()
    a.validation_failures_total.inc()
    assert "nvda_data_validation_failures_total 1.0" in a.render().decode()
    assert "nvda_data_validation_failures_total 0.0" in b.render().decode()
