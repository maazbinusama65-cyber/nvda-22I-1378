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
| Drift detection (feature PSI+KS, performance Brier) and automatic retrain controller wired into the agent | **working**, tested (DECISIONS D9, D10); feature drift is detectable for roughly 60 sessions after a shift and then fades (see Limitations) | `src/nvda/drift.py`, `src/nvda/retrain.py`, `tests/` |
| Dockerfile and Compose stack (app, MLflow, Prometheus, Alertmanager, Grafana; named volumes, healthchecks) | **working**: the five services were observed `healthy` and `/ready` returned `model_version nvda-v1` on a stack started by the Phase 6 session; I did not build it fresh myself | `Dockerfile`, `compose.yaml`, `monitoring/` |
| Prometheus alert rules, provisioned Grafana dashboard, Alertmanager to Slack via bot token | **working**, delivery evidenced with a forced drift alert (notifications sent, zero failed; the message was not read back from Slack by API) | `monitoring/`, `evidence/slack_alert_delivery.md` |
| GitHub Actions CI (tests with 80% coverage gate; image build job) | **working** (workflow merged, CI green) | `.github/workflows/ci.yml` |
| Versioned image publication to GHCR | *unverified*: the workflow has a publish job, but I have not seen a published package | `.github/workflows/ci.yml` |
| Individualized exercise (`challenge.md`) | *not yet issued/answered* | scaffold only |

## Quick start

Prerequisites: Python 3.12+, Git, DVC (installed by `requirements.txt`). Docker is needed only for the compose
stack.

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

The service also runs as `python -m nvda.api` (with `DATA_MODE` from the environment). The Compose stack wraps it;
both modes use the same command, with `DATA_MODE` as the only switch:

```powershell
copy .env.example .env   # .env is git-ignored; fill it in locally, never commit it
docker compose up --build -d
```

Services and host ports: app `:8000` (`/health /ready /prediction/latest /metrics /agent/status`), MLflow `:5000`,
Prometheus `:9090`, Alertmanager `:9093`, Grafana `:3000`. State and evidence live in the named volumes
`app_state` and `app_evidence`, so `docker compose down` (without `-v`) keeps them.

**Slack alerts.** Alertmanager posts with the bot token through `chat.postMessage`, so it needs `SLACK_BOT_TOKEN`
and `SLACK_CHANNEL` (a channel the bot is invited to) in `.env`. The entrypoint writes the token to a tmpfs file
and the config references it via `credentials_file`; it is never in an image, in `compose.yaml` or in Git.
`SLACK_APP_TOKEN` (Socket Mode) is not needed by Alertmanager.

- `DATA_MODE=offline`: reads the local CSV (one OPEN event for its last bar), never contacts the instructor API,
  sends no central evidence, needs no credentials.
- `DATA_MODE=replay`: needs `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` (and optionally Slack settings).
  It must refuse to start if they are missing.

Drift and quality-gate thresholds are deliberately **not** environment variables; they are frozen in code and
justified in [DECISIONS.md](DECISIONS.md).

### Live deployment (Render)

- **URL:** https://nvda-22i-1378.onrender.com (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`; settings popup on `/`).
- Deploy with **New > Blueprint** on this repo; `render.yaml` builds the same `Dockerfile` (default `app` stage) with a
  persistent disk at `/state`. The dev dataset is baked into the image, so a fresh disk trains its first model on start.
- The service starts in `offline` mode. The instructor opens the home page (`/`), clicks **Replay settings**, enters
  the admin key (`SETUP_ADMIN_KEY`, generated by Render under Environment) plus `MARKET_API_URL`, `MARKET_API_TOKEN`
  and `SESSION_ID`, and saves. Values persist on the disk and the service restarts itself to apply them.
- The popup is disabled while `SETUP_ADMIN_KEY` is empty, never shows the token again, and locks out repeated wrong keys.
  The Prometheus, Alertmanager and Grafana stack from `compose.yaml` is **not** part of the Render service.
- Slack on Render: set `SLACK_BOT_TOKEN` and `SLACK_CHANNEL` in the dashboard; the app itself posts (best effort, never
  logs the token) on drift detected, retrain outcome and a refused submission. In Compose, Alertmanager does this instead.

## Architecture

One FastAPI service with an agent loop (SQLite state, JSONL evidence under `EVIDENCE_PATH`), MLflow, Prometheus
to Alertmanager to Slack, and Grafana, all under one Compose file (original diagram in [PLAN.md](PLAN.md)). The
agent checks drift on each event and hands alerts to a retrain controller that trains off the polling thread and
goes through the promotion gate.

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
- **Drift.** Markets change regime. Feature drift compares the newest 60 sessions with the 250 before them, so a
  shift becomes detectable only after about 60 sessions of the new regime and **fades once the shift fills the
  reference window**. A slow volatility-only creep is not alarmed. Thresholds were calibrated only on stable data
  (DECISIONS D9). v2 is a simulation, not observed drift, and no real drift has been observed.
- **Pickle/library coupling.** A saved model is tied to its scikit-learn version; the agent's serving guard fits a
  fallback from the visible bars instead of loading on a mismatch or when `trained_through > as_of` (DECISIONS D8).
- **Rehearsal only.** The agent has run end to end only against my own mock market, not against the instructor's
  API, and the mock's data is simulated. No replay has happened yet, so there is no committed
  `predictions.jsonl` / `agent_events.jsonl` / `agent_receipts.jsonl` evidence; `export_evidence.py` produces it
  after a run.
- **Slack proof is indirect.** The delivery evidence shows Alertmanager sent notifications with zero failures; the
  message was not read back from Slack through an API.
- **Scaling.** Replay state is per instance (one decision per event); the stack is not designed for horizontal scale.
