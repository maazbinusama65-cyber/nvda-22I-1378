# NVDA Market Intelligence — roll no. 22I-1378

A self-operating service that estimates **P(NVDA closes higher next session than today)**, submits one
prediction per instructor-released trading event, watches its own data and model for drift, and retrains and
swaps models through an explicit quality gate. This is a lab project for the MLOps open lab (spec v2.0), not a
trading product.

> **Read this first: what actually works today.** The table below is the honest state of this branch. Items
> marked *pending* are planned in [PLAN.md](PLAN.md) and are built in separate phases; they are **not** claimed
> as working until they are on `main` and verified. Documentation is not evidence; `evidence/` is.

| Area | State | Where / evidence |
|---|---|---|
| Data validation, canonical snapshot hash, CSV loader | **working**, unit-tested | `src/nvda/data/`, `tests/data/` |
| DVC data versions (v1 real, v2 simulated shift), in-repo remote | **working** | `data/raw/nvda.csv.dvc`, `data/sim/nvda_v2.csv.dvc`, `evidence/data_versions.md` |
| Leakage-safe features, walk-forward evaluation, candidates | **working**, unit-tested | `src/nvda/features.py`, `src/nvda/model/`, `evidence/phase2_results.md` |
| Promotion gate, model registry, rollback, MLflow-tracked training | **working**, unit-tested | `src/nvda/model/gate.py`, `registry.py`, `lifecycle.py`, `evidence/promotions.jsonl`, `evidence/mlflow_runs.json` |
| Evidence export and submission verification scripts | **working**, unit-tested | `scripts/export_evidence.py`, `scripts/verify_submission.py` |
| FastAPI service (`/health /ready /prediction/latest /metrics /agent/status`), agent loop with persist-before-send idempotent submission, central evidence outbox, mock market | **working**, tested (287 tests, 95% coverage); one rehearsal against the mock market produced 3 events, predictions, receipts and snapshots | `src/nvda/api/`, `src/nvda/agent/`, `src/nvda/mock_market/`, `tests/agent/`, `tests/api/`, DECISIONS D8 |
| Drift detection and automatic retraining wiring | *pending (Phase 5, PR #3 not merged)*; the agent has the hooks (`DriftChecker`, `Retrainer`) but only no-op implementations on `main` | none yet |
| Dockerfile, Docker Compose stack, Prometheus/Grafana/Alertmanager, Slack alerts | *pending (Phase 6)* | none yet |
| GitHub Actions CI (tests with 80% coverage gate; image job skips until a Dockerfile exists) | **working** (workflow merged, CI green) | `.github/workflows/ci.yml` |
| Versioned image publication to GHCR | *pending (needs the Dockerfile)* | none yet |
| Individualized exercise (`challenge.md`) | *not yet issued/answered* | scaffold only |

## Quick start

Prerequisites: Python 3.12+, Git, DVC (installed by `requirements.txt`). Docker is needed only for the compose
stack (pending).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
dvc pull                 # fetches data/raw/nvda.csv and data/sim/nvda_v2.csv from the in-repo dvc-remote/
make test                # pytest with coverage
make train               # one training cycle: gate + registry + MLflow (state/ is git-ignored)
make mock-market         # simulated instructor API on :9000 (not market data)
make api                 # the service on :8000 (config from environment, see .env.example)
```

### Offline vs replay

The service runs today as `python -m nvda.api` (with `DATA_MODE` from the environment). The Compose stack that
wraps it is **pending (Phase 6)**; both modes are meant to use the same command, with `DATA_MODE` as the only switch:

```powershell
copy .env.example .env   # .env is git-ignored; fill it in locally, never commit it
docker compose up --build -d
```

- `DATA_MODE=offline`: reads the local CSV (one OPEN event for its last bar), never contacts the instructor API,
  sends no central evidence, needs no credentials.
- `DATA_MODE=replay`: needs `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` (and optionally Slack settings).
  It must refuse to start if they are missing.

Drift and quality-gate thresholds are deliberately **not** environment variables; they are frozen in code and
justified in [DECISIONS.md](DECISIONS.md).

## Architecture

Planned shape (full diagram in [PLAN.md](PLAN.md)): one FastAPI service with an agent loop, SQLite state, MLflow,
Prometheus to Alertmanager to Slack, and Grafana, all under one Compose file. Built on `main` today: the FastAPI
service and agent loop (SQLite state, JSONL evidence under `EVIDENCE_PATH`), the mock market and the model/data
core below. Prometheus metrics render from `/metrics`, but nothing scrapes them until Phase 6.

The model and data core the service sits on:

```
data/raw/nvda.csv (DVC v1) --+
data/sim/nvda_v2.csv (v2)  --+--> data.loader / validate / snapshot --> features (past-only) --> evaluate (walk-forward)
                                                                                                        |
                                                                      candidates --> gate (frozen criteria)
                                                                                                        |
                          lifecycle.run_training_cycle --> registry (current / rollback) + MLflow
                                                       \--> promotions.jsonl, model_manifest.json
```

| Module | Responsibility |
|---|---|
| `nvda.data.validate` | reject (never repair) malformed rows with structured reasons |
| `nvda.data.snapshot` | canonical JSON + SHA-256 of the received snapshot; latest snapshot wins per date |
| `nvda.features` | features at row *t* use rows <= *t*; label = close(t+1) > close(t), ties DOWN |
| `nvda.model.evaluate` | expanding-window walk-forward, grader-style baseline, `LeakageError` guard |
| `nvda.model.gate` | pure promotion function with frozen thresholds (`FROZEN_GATE`) |
| `nvda.model.registry` | versioned models, SHA-pinned `current.json`, `rollback` |
| `nvda.model.lifecycle` | one training cycle: fit, gate, register or reject, log to MLflow |
| `nvda.agent` | state machine and policy: fetch, validate, drift check, predict or abstain, submit, record; SQLite idempotency; evidence outbox |
| `nvda.api` | FastAPI app exposing health, readiness, latest prediction, metrics and agent status |
| `nvda.mock_market` | my own simulated instructor API (malformed rows, corrections, 429/503) used for rehearsal and tests |

## Data and DVC

- **v1**: instructor's NVDA rows, 1259 sessions, 2013-02-08 to 2018-02-07, zero validation issues. Real data.
- **v2**: v1 plus 150 **simulated** sessions (2x volatility, negative drift, lower volume). It is not market
  data. It exists to exercise the lifecycle (it makes the gate reject) and, later, drift detection. It is never
  used to train the serving model.
- Remote: `dvc-remote/` inside this repository, so `dvc pull` works from a fresh clone with no external storage.
  `.gitattributes` pins LF line endings; without it a Windows checkout changes the md5 of DVC objects.
- Hashes and lineage: [evidence/data_versions.md](evidence/data_versions.md).

## Model lifecycle

1. A candidate is fitted on all rows before the most recent 120 labelled rows, then scored on those 120 rows
   together with the incumbent and the grader's baseline.
2. **Promote** only if there are enough rows, the candidate's Brier beats the incumbent's by at least 0.0005, it is
   no worse than the baseline, and all metrics are finite. Otherwise **reject** (the incumbent keeps serving; that
   is the fallback) or **blocked** (not enough data). Details: DECISIONS D7.
3. `ModelRegistry.rollback` restores the previous version. Every outcome is appended to `promotions.jsonl` with the
   MLflow run id and data hashes; `current.json` pins the serving model's SHA-256 and loading verifies it.
4. Recorded outcomes: run 1 (v1) promoted `nvda-v1`; run 2 (v2, simulated shift) was rejected
   (`WORSE_THAN_BASELINE`) and `nvda-v1` stayed in service. See `evidence/promotions.jsonl`.

## Evidence and submission tooling

```powershell
python scripts/export_evidence.py --source <volume-or-state-dir> --mlruns state/mlruns
python scripts/verify_submission.py
```

`export_evidence.py` copies predictions, agent events and receipts, raw snapshots, the model manifest, the
promotion log and an MLflow run summary into `evidence/`, redacting secret-shaped strings. `verify_submission.py`
checks the required files and `submission.json` keys, that `.env` is git-ignored and not tracked, that
`prompts.jsonl` has the required keys, and scans tracked files and `evidence/` for Slack tokens, bearer tokens
and webhook URLs. It exits non-zero on any failure and never prints a matched value.

## Limitations (please read)

- **No directional edge has been shown.** Out of sample, no feature-based model beat the historical UP rate
  (DECISIONS D4). Daily direction is close to a coin flip; the base rate in the dev data is 54% UP. The service
  produces probabilities near that base rate. On the 250-row holdout the serving model scored Brier 0.2461
  against 0.2468 for the null base-rate model (grader baseline 0.2508). That difference is far inside noise and is not skill.
- **The serving model was chosen after seeing results** (DECISIONS D6), so that retraining changes something
  real. The pre-registered rule had picked the null base-rate model. This is a post-hoc choice.
- **The grader baseline is noisy**, so scoring better than it can reflect steadiness rather than prediction.
- **No guarantee of returns.** Nothing here is investment advice; do not trade on these outputs.
- **Data availability and quality.** Predictions depend on the instructor's feed; malformed or late data leads to
  abstention or a missed event by design, once the agent exists.
- **Drift.** Markets change regime. Drift detection and automatic retraining are *pending* (Phase 5); today only the
  gate, registry and agent hooks exist, and v2 is a simulation, not observed drift.
- **Pickle/library coupling.** A saved model is tied to its scikit-learn version; the agent's serving guard fits a
  fallback from the visible bars instead of loading on a mismatch or when `trained_through > as_of` (DECISIONS D8).
- **Rehearsal only.** The agent has run end to end only against my own mock market, not against the instructor's
  API, and the mock's data is simulated. No replay has happened yet.
- **Scaling.** Replay state is per instance (one decision per event); the stack is not designed for horizontal scale.
