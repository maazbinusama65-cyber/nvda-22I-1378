import json
import subprocess
from pathlib import Path

import pytest

import verify_submission as vs

SLACK_BOT = "xox" + "b-" + "1234567890-abcdefghijklmnop"
KEYS = ["challenge_path", "roll_no", "repo_url", "plan_path", "compose_path", "test_command",
        "train_command", "evidence_path", "prompt_log_path", "model_manifest_path", "ci_workflow_path"]


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def write(root: Path, rel: str, text: str = "x\n") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "t")
    for rel in ["README.md", "PLAN.md", "DECISIONS.md", "compose.yaml", ".env.example", "Dockerfile",
                ".github/workflows/ci.yml", ".dvc/config", "data/raw/nvda.csv.dvc", "src/nvda/__init__.py",
                "tests/test_a.py", "challenge.md", "monitoring/prometheus.yml", "evidence/model_manifest.json"]:
        write(tmp_path, rel)
    write(tmp_path, ".gitignore", ".env\n")
    write(tmp_path, "prompts.jsonl", json.dumps({k: "v" for k in vs.PROMPT_KEYS}) + "\n")
    write(tmp_path, "submission.json", json.dumps({
        "challenge_path": "challenge.md", "roll_no": "22I-1378",
        "repo_url": "https://github.com/o/nvda-22I-1378", "plan_path": "PLAN.md",
        "compose_path": "compose.yaml", "test_command": "make test", "train_command": "make train",
        "evidence_path": "evidence/", "prompt_log_path": "prompts.jsonl",
        "model_manifest_path": "evidence/model_manifest.json",
        "ci_workflow_path": ".github/workflows/ci.yml"}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def failures(root: Path) -> list[str]:
    return [f.message for f in vs.verify(root) if f.level == "FAIL"]


def test_clean_repo_passes(repo):
    assert failures(repo) == []
    assert vs.main(["--root", str(repo)]) == 0


def test_missing_required_file_fails(repo):
    (repo / "Dockerfile").unlink()
    git(repo, "add", "-A")
    assert any("Dockerfile" in m for m in failures(repo))
    assert vs.main(["--root", str(repo)]) == 1


def test_compose_alternative_name_accepted(repo):
    (repo / "compose.yaml").rename(repo / "docker-compose.yml")
    sub = json.loads((repo / "submission.json").read_text())
    sub["compose_path"] = "docker-compose.yml"
    (repo / "submission.json").write_text(json.dumps(sub))
    git(repo, "add", "-A")
    assert failures(repo) == []


@pytest.mark.parametrize("key", KEYS)
def test_missing_submission_key_fails(repo, key):
    sub = json.loads((repo / "submission.json").read_text())
    del sub[key]
    (repo / "submission.json").write_text(json.dumps(sub))
    assert any(key in m for m in failures(repo))


def test_submission_path_must_exist(repo):
    sub = json.loads((repo / "submission.json").read_text())
    sub["plan_path"] = "NOPE.md"
    (repo / "submission.json").write_text(json.dumps(sub))
    assert any("plan_path" in m for m in failures(repo))


def test_wrong_roll_no_fails(repo):
    sub = json.loads((repo / "submission.json").read_text())
    sub["roll_no"] = "99X-0000"
    (repo / "submission.json").write_text(json.dumps(sub))
    assert any("roll_no" in m for m in failures(repo))


def test_env_must_be_git_ignored(repo):
    write(repo, ".gitignore", "*.pyc\n")
    assert any(".env" in m and "ignored" in m for m in failures(repo))


def test_secret_in_tracked_file_fails_and_value_not_echoed(repo):
    write(repo, "README.md", f"token {SLACK_BOT}\n")
    git(repo, "add", "-A")
    msgs = failures(repo)
    assert any("README.md" in m for m in msgs)
    assert all(SLACK_BOT not in m for m in msgs)


def test_secret_in_untracked_evidence_fails(repo):
    write(repo, "evidence/trace.jsonl", f'{{"h":"Authorization: Bearer {"a" * 24}"}}\n')
    assert any("evidence/trace.jsonl" in m for m in failures(repo))


def test_tracked_env_file_fails(repo):
    write(repo, ".env", "X=1\n")
    git(repo, "add", "-f", ".env")
    assert any(".env" in m and "tracked" in m for m in failures(repo))


def test_bad_prompt_log_fails(repo):
    write(repo, "prompts.jsonl", '{"id":"P001"}\nnot json\n')
    msgs = failures(repo)
    assert any("prompts.jsonl" in m for m in msgs)


def test_unfilled_challenge_is_warning_not_failure(repo):
    write(repo, "challenge.md", "TODO(INSTRUCTOR-EXERCISE): fill in\n")
    findings = vs.verify(repo)
    assert any(f.level == "WARN" and "challenge.md" in f.message for f in findings)
    assert not any(f.level == "FAIL" for f in findings)
    assert vs.main(["--root", str(repo), "--strict"]) == 1
