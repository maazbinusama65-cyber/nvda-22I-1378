"""Collect operational evidence from a running stack's volumes/paths into evidence/, redacting secrets.

Examples:
  python scripts/export_evidence.py --source state --source /path/to/evidence-volume
  python scripts/export_evidence.py --from-container nvda-app:/evidence --mlruns state/mlruns
Sources are searched in order; the first hit for each file wins. Originals are never modified.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from secret_patterns import find_secrets, redact  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_FILES = ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl", "promotions.jsonl",
                  "model_manifest.json")
SNAPSHOT_DIRS = ("snapshots", "raw_snapshots", "raw")
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".csv", ".yaml", ".yml", ".log"}


@dataclass
class ExportReport:
    copied: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    redacted: list[str] = field(default_factory=list)


def _copy_one(src: Path, dest: Path, rel: str, report: ExportReport) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in TEXT_SUFFIXES:
        text = src.read_text(encoding="utf-8", errors="replace")
        if find_secrets(text):
            text = redact(text)
            report.redacted.append(rel)
        dest.write_text(text, encoding="utf-8", newline="\n")
    else:
        shutil.copy2(src, dest)
    report.copied.append(rel)


def _find_file(sources: list[Path], name: str) -> Path | None:
    for src in sources:
        if src.is_dir():
            hit = next((p for p in sorted(src.rglob(name)) if p.is_file()), None)
            if hit:
                return hit
    return None


def _find_dir(sources: list[Path], names: tuple[str, ...]) -> Path | None:
    for src in sources:
        if not src.is_dir():
            continue
        for name in names:
            hit = next((p for p in sorted(src.rglob(name)) if p.is_dir()), None)
            if hit:
                return hit
    return None


def _read_value(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _last_metric(path: Path) -> float | None:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        return float(lines[-1].split()[1]) if lines else None
    except (IndexError, ValueError):
        return None


def summarize_mlruns(mlruns: Path) -> list[dict]:
    """Summarise a MLflow file-store without importing mlflow: run id, status, params, metrics, tags."""
    runs = []
    for meta in sorted(mlruns.glob("*/*/meta.yaml")):
        run_dir = meta.parent
        info = {}
        for line in meta.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition(":")
            if sep and not line.startswith((" ", "-")):
                info[key.strip()] = value.strip().strip("'\"")
        sub = {name: {p.name: _read_value(p) for p in (run_dir / name).rglob("*") if p.is_file()}
               for name in ("params", "tags") if (run_dir / name).is_dir()}
        metrics = {p.name: _last_metric(p) for p in (run_dir / "metrics").rglob("*") if p.is_file()} \
            if (run_dir / "metrics").is_dir() else {}
        runs.append({"run_id": info.get("run_id", run_dir.name), "experiment_id": info.get("experiment_id"),
                     "run_name": info.get("run_name"), "status": info.get("status"),
                     "params": sub.get("params", {}), "metrics": metrics, "tags": sub.get("tags", {})})
    return runs


def _registry_manifest(sources: list[Path]) -> Path | None:
    """The serving model's sidecar manifest: registry/current.json -> registry/versions/<v>/model.json."""
    for src in sources:
        if not src.is_dir():
            continue
        for current in sorted(src.rglob("current.json")):
            try:
                version = json.loads(current.read_text(encoding="utf-8"))["version"]
            except (KeyError, ValueError, OSError):
                continue
            sidecar = current.parent / "versions" / str(version) / "model.json"
            if sidecar.is_file():
                return sidecar
    return None


def export_evidence(sources: list[Path], out: Path, mlruns: Path | None = None) -> ExportReport:
    report = ExportReport()
    out = Path(out)
    sources = [Path(s) for s in sources]
    for name in EVIDENCE_FILES:
        hit = _find_file(sources, name)
        if hit is None and name == "model_manifest.json":
            hit = _registry_manifest(sources)
        if hit is None:
            report.missing.append(name)
        elif hit.resolve() != (out / name).resolve():
            _copy_one(hit, out / name, name, report)
    snap = _find_dir(sources, SNAPSHOT_DIRS)
    if snap is None:
        report.missing.append("snapshots/")
    else:
        for path in sorted(p for p in snap.rglob("*") if p.is_file()):
            rel = f"snapshots/{path.relative_to(snap).as_posix()}"
            _copy_one(path, out / rel, rel, report)
    if mlruns is not None and Path(mlruns).is_dir():
        runs = summarize_mlruns(Path(mlruns))
        out.mkdir(parents=True, exist_ok=True)
        text = json.dumps(runs, indent=2, sort_keys=True)
        if find_secrets(text):
            text = redact(text)
            report.redacted.append("mlflow_runs.json")
        (out / "mlflow_runs.json").write_text(text, encoding="utf-8", newline="\n")
        report.copied.append("mlflow_runs.json")
    else:
        report.missing.append("mlflow_runs.json")
    return report


def _docker_cp(spec: str, dest: Path) -> Path:
    target = dest / spec.replace(":", "_").replace("/", "_")
    subprocess.run(["docker", "cp", spec, str(target)], check=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, action="append", default=[], help="directory to search")
    parser.add_argument("--from-container", action="append", default=[], metavar="CONTAINER:PATH",
                        help="docker cp this path into a temp dir and search it")
    parser.add_argument("--mlruns", type=Path, default=ROOT / "state" / "mlruns")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        sources = list(args.source) or [ROOT / "state"]
        sources += [_docker_cp(spec, Path(tmp)) for spec in args.from_container]
        report = export_evidence(sources, args.out, mlruns=args.mlruns)
    print(f"copied {len(report.copied)} file(s) to {args.out}")
    if report.redacted:
        print("redacted secret-shaped content in: " + ", ".join(report.redacted))
    if report.missing:
        print("not found (stack not run yet?): " + ", ".join(report.missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
