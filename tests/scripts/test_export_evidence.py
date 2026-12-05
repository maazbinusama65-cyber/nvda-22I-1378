import json
from pathlib import Path

import export_evidence as ee

SLACK_BOT = "xox" + "b-" + "1234567890-abcdefghijklmnop"


def write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def make_src(tmp_path: Path) -> Path:
    src = tmp_path / "src_evidence"
    write(src / "predictions.jsonl", '{"event_id":"e1","p_up":0.55}\n')
    write(src / "agent_events.jsonl", '{"action":"DRIFT_CHECK"}\n')
    write(src / "agent_receipts.jsonl", '{"status":"accepted"}\n')
    write(src / "promotions.jsonl", '{"action":"PROMOTE"}\n')
    write(src / "snapshots" / "e1.json", '{"bars":[]}')
    write(src / "model_manifest.json", '{"model_version":"nvda-v1"}')
    return src


def test_copies_known_files_and_snapshots(tmp_path):
    out = tmp_path / "out"
    report = ee.export_evidence([make_src(tmp_path)], out)
    for rel in ["predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl", "promotions.jsonl",
                "model_manifest.json", "snapshots/e1.json"]:
        assert (out / rel).is_file(), rel
    assert "predictions.jsonl" in report.copied
    assert report.missing == ["mlflow_runs.json"]


def test_missing_files_reported_not_fatal(tmp_path):
    src = tmp_path / "s"
    write(src / "predictions.jsonl", "{}\n")
    report = ee.export_evidence([src], tmp_path / "out")
    assert "agent_events.jsonl" in report.missing


def test_secrets_redacted_in_copies_and_originals_untouched(tmp_path):
    src = make_src(tmp_path)
    leaky = write(src / "agent_events.jsonl", json.dumps({"note": f"sent {SLACK_BOT}"}) + "\n")
    out = tmp_path / "out"
    report = ee.export_evidence([src], out)
    text = (out / "agent_events.jsonl").read_text(encoding="utf-8")
    assert SLACK_BOT not in text and "REDACTED" in text
    assert SLACK_BOT in leaky.read_text(encoding="utf-8")
    assert "agent_events.jsonl" in report.redacted


def test_later_source_does_not_overwrite_earlier_hit(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a / "predictions.jsonl", "A\n")
    write(b / "predictions.jsonl", "B\n")
    out = tmp_path / "out"
    ee.export_evidence([a, b], out)
    assert (out / "predictions.jsonl").read_text() == "A\n"


def test_mlflow_summary_from_file_store(tmp_path):
    run = tmp_path / "mlruns" / "1" / "abc123"
    write(run / "meta.yaml", "run_id: abc123\nexperiment_id: '1'\nstatus: 3\nrun_name: r1\n")
    write(run / "metrics" / "brier", "1 0.2450 0\n")
    write(run / "params" / "candidate", "shrunk_c0.01_l0.25")
    write(run / "tags" / "dvc_md5", "42b7")
    out = tmp_path / "out"
    report = ee.export_evidence([make_src(tmp_path)], out, mlruns=tmp_path / "mlruns")
    summary = json.loads((out / "mlflow_runs.json").read_text(encoding="utf-8"))
    assert summary[0]["run_id"] == "abc123"
    assert summary[0]["metrics"]["brier"] == 0.245
    assert summary[0]["params"]["candidate"] == "shrunk_c0.01_l0.25"
    assert "mlflow_runs.json" in report.copied


def make_real_layout(tmp_path: Path) -> tuple[Path, Path]:
    """Mirrors what `python -m nvda.api` writes: EVIDENCE_PATH logs + snapshots/<session>/, STATE_DIR registry."""
    ev, state = tmp_path / "ev", tmp_path / "state"
    for name in ("agent_events.jsonl", "predictions.jsonl", "agent_receipts.jsonl"):
        write(ev / name, '{"event_id":"evt-0001"}\n')
    write(ev / "snapshots" / "mock-session" / "evt-0001-f4d304dac2bb.json", '{"bars":[]}')
    reg = state / "registry"
    write(reg / "current.json", json.dumps({"version": "nvda-v1", "history": ["nvda-v1"]}))
    write(reg / "promotions.jsonl", '{"action":"PROMOTE"}\n')
    write(reg / "versions" / "nvda-v1" / "model.json", '{"model_version":"nvda-v1","model_sha256":"ab"}')
    (reg / "versions" / "nvda-v1" / "model.joblib").write_bytes(b"\x00binary")
    return ev, state


def test_real_agent_layout_including_registry_manifest(tmp_path):
    ev, state = make_real_layout(tmp_path)
    out = tmp_path / "out"
    report = ee.export_evidence([ev, state], out)
    assert report.missing == ["mlflow_runs.json"]
    assert (out / "snapshots" / "mock-session" / "evt-0001-f4d304dac2bb.json").is_file()
    manifest = json.loads((out / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_version"] == "nvda-v1"
    assert not list(out.rglob("*.joblib"))  # model binaries are not evidence to copy


def test_no_registry_manifest_is_reported_missing(tmp_path):
    ev, state = make_real_layout(tmp_path)
    (state / "registry" / "current.json").unlink()
    report = ee.export_evidence([ev, state], tmp_path / "out")
    assert "model_manifest.json" in report.missing
