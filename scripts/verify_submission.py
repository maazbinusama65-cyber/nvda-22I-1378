"""Pre-submission checker: required files, submission.json keys, prompt log shape, .env hygiene, secret scan.

Exit code 0 = no FAIL findings (WARN allowed unless --strict). Secret values are never printed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from secret_patterns import find_secrets  # noqa: E402

ROLL_NO = "22I-1378"
SUBMISSION_KEYS = ("challenge_path", "roll_no", "repo_url", "plan_path", "compose_path", "test_command",
                   "train_command", "evidence_path", "prompt_log_path", "model_manifest_path",
                   "ci_workflow_path")
PATH_KEYS = ("challenge_path", "plan_path", "compose_path", "evidence_path", "prompt_log_path",
             "model_manifest_path", "ci_workflow_path")
PROMPT_KEYS = ("id", "timestamp_utc", "tool", "task", "prompt", "response", "parent_id", "decision",
               "verification", "evidence_ref")
REQUIRED_FILES = ("README.md", "PLAN.md", "DECISIONS.md", ".env.example", "Dockerfile", "challenge.md",
                  "prompts.jsonl", "submission.json")
REQUIRED_DIRS = ("src", "tests", "monitoring", "evidence", ".dvc")
EVIDENCE_EXPECTED = ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl",
                     "model_manifest.json", "promotions.jsonl")
SCAN_SKIP_PARTS = {"dvc-remote", ".git", ".venv", "__pycache__"}
MAX_SCAN_BYTES = 5_000_000
TODO_MARKER = "TODO(INSTRUCTOR-EXERCISE)"


@dataclass(frozen=True)
class Finding:
    level: str  # FAIL | WARN
    message: str


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def _fail(msg: str) -> Finding:
    return Finding("FAIL", msg)


def _check_required(root: Path) -> list[Finding]:
    out = [_fail(f"missing required file: {f}") for f in REQUIRED_FILES if not (root / f).is_file()]
    out += [_fail(f"missing required directory: {d}/") for d in REQUIRED_DIRS if not (root / d).is_dir()]
    if not any((root / n).is_file() for n in ("compose.yaml", "docker-compose.yml")):
        out.append(_fail("missing required file: compose.yaml (or docker-compose.yml)"))
    wf = root / ".github" / "workflows"
    if not (wf.is_dir() and any(wf.glob("*.y*ml"))):
        out.append(_fail("missing required .github/workflows/*.yml"))
    has_dvc = (root / "dvc.yaml").is_file() or any(
        p for p in root.rglob("*.dvc") if not SCAN_SKIP_PARTS & set(p.relative_to(root).parts))
    if not has_dvc:
        out.append(_fail("missing DVC definition: no *.dvc or dvc.yaml"))
    return out


def _check_submission(root: Path) -> list[Finding]:
    path = root / "submission.json"
    if not path.is_file():
        return []
    try:
        sub = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [_fail(f"submission.json is not valid JSON: {exc}")]
    out = [_fail(f"submission.json missing key: {k}") for k in SUBMISSION_KEYS if k not in sub]
    if "roll_no" in sub and sub["roll_no"] != ROLL_NO:
        out.append(_fail(f"submission.json roll_no must be {ROLL_NO}"))
    for key in PATH_KEYS:
        if key in sub and not (root / str(sub[key])).exists():
            out.append(_fail(f"submission.json {key} points to a missing path: {sub[key]}"))
    for key in ("test_command", "train_command", "repo_url"):
        if key in sub and not str(sub[key]).strip():
            out.append(_fail(f"submission.json {key} is empty"))
    return out


def _check_prompt_log(root: Path) -> list[Finding]:
    path = root / "prompts.jsonl"
    if not path.is_file():
        return []
    out: list[Finding] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            out.append(_fail(f"prompts.jsonl line {n} is not valid JSON"))
            continue
        missing = [k for k in PROMPT_KEYS if k not in obj]
        if missing:
            out.append(_fail(f"prompts.jsonl line {n} missing keys: {', '.join(missing)}"))
    return out


def _check_env_hygiene(root: Path) -> list[Finding]:
    out: list[Finding] = []
    if _git(root, "check-ignore", "-q", ".env").returncode != 0:
        out.append(_fail(".env is not git-ignored"))
    tracked = _git(root, "ls-files", "--", ".env").stdout.strip()
    if tracked:
        out.append(_fail(".env is tracked by git"))
    return out


def _scan_targets(root: Path) -> list[Path]:
    names = _git(root, "ls-files", "-z").stdout.split("\0")
    files = {root / n for n in names if n}
    evidence = root / "evidence"
    if evidence.is_dir():
        files |= {p for p in evidence.rglob("*") if p.is_file()}
    return sorted(p for p in files if p.is_file()
                  and not SCAN_SKIP_PARTS & set(p.relative_to(root).parts)
                  and p.stat().st_size <= MAX_SCAN_BYTES)


def _check_secrets(root: Path) -> list[Finding]:
    out: list[Finding] = []
    for path in _scan_targets(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary: DVC objects, pickles
        kinds = sorted({name for name, _ in find_secrets(text)})
        if kinds:
            rel = path.relative_to(root).as_posix()
            out.append(_fail(f"secret-shaped content in {rel}: {', '.join(kinds)}"))
    return out


def _check_warnings(root: Path) -> list[Finding]:
    out: list[Finding] = []
    challenge = root / "challenge.md"
    if challenge.is_file() and TODO_MARKER in challenge.read_text(encoding="utf-8"):
        out.append(Finding("WARN", "challenge.md still contains the unfilled instructor-exercise TODO"))
    evidence = root / "evidence"
    for name in EVIDENCE_EXPECTED:
        if evidence.is_dir() and not any(evidence.rglob(name)):
            out.append(Finding("WARN", f"evidence/ has no {name} yet (export from the running stack)"))
    return out


def verify(root: Path) -> list[Finding]:
    root = Path(root)
    return (_check_required(root) + _check_submission(root) + _check_prompt_log(root)
            + _check_env_hygiene(root) + _check_secrets(root) + _check_warnings(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--strict", action="store_true", help="treat WARN as failure")
    args = parser.parse_args(argv)
    findings = verify(args.root)
    for f in findings:
        print(f"[{f.level}] {f.message}")
    fails = sum(f.level == "FAIL" for f in findings)
    warns = len(findings) - fails
    print(f"{fails} failure(s), {warns} warning(s)")
    return 1 if fails or (args.strict and warns) else 0


if __name__ == "__main__":
    raise SystemExit(main())
