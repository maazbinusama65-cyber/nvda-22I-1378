# PLAN.md — NVDA Market Intelligence (roll no. 22I-1378)

Initial plan, written before any code. Later changes go in the **Evolution log** at the bottom,
not by rewriting history — the rubric awards marks for the plan *and* its evolution.

Source of truth: the lab README at `hammadmajeed/mlops_fall_26_open_lab` (spec v2.0).
Budget: **240 minutes**. Every phase below has a time box, an exit gate (how I know it is done),
and the rubric marks it earns, so I can cut scope by marks-per-minute if I fall behind.

## 0. What we are building

A self-operating service that, once per instructor-released trading session (replay mode),
polls the market API, validates the snapshot, checks drift, predicts P(NVDA next close > today's
close), submits exactly one prediction per event, and ships operational evidence — while
retraining and swapping models on its own when drift is detected. Offline mode does the same
against the local CSV and a mock of the contract, never touching the instructor API.

### Non-negotiables (cheap to forget, expensive to lose)

- Exactly **one** accepted decision per `(session_id, event_id)`; persist the envelope **before**
  sending; retries resend the *same* envelope; never mark accepted without a receipt.
- Never block an on-time prediction to upload evidence. Evidence upload is a separate, retried path.
- Latest snapshot is authoritative for the dates it covers; never blindly append; keep the
  originally received snapshot on disk even if a later one repairs it.
- Training cutoff <= `as_of`. Label for row *t* needs the close of *t+1*; ties are DOWN.
- Decision thresholds (drift, quality gate) live **in code**, justified in `DECISIONS.md`;
  environment variables only carry connection settings. No secrets in Git, traces or dashboards.
- Same `docker compose up --build -d` for both modes; `DATA_MODE` is the only switch.

## 1. Architecture (one service, a few sidecars)

```
                      +---------------------- docker compose ----------------------+
 instructor API  <--> |  app (FastAPI :8000 + agent loop thread)                     |
 (replay only)        |    agent -> tools: fetch, validate, drift, predict, submit,  |
                      |                    retrain, quality_gate, promote/reject     |
 data/nvda.csv  ----> |    state: SQLite (receipts, pending, labels)  [named volume] |
 (offline)            |    evidence/: predictions.jsonl, agent_events.jsonl,         |
                      |               agent_receipts.jsonl, raw snapshots, models    |
                      |  mlflow (tracking + registry, sqlite/file backend, volume)   |
                      |  prometheus -> alertmanager -> Slack ; grafana (provisioned) |
                      +--------------------------------------------------------------+
```

Planned layout (`src/` package `nvda`):

| Path | Responsibility |
|---|---|
| `config.py` | env parsing + validation; frozen policy constants (drift/gate) |
| `data/validate.py` | row + series validation, returns clean frame **and** reasons |
| `data/snapshot.py` | canonical JSON, `data_sha256`, merge-with-authoritative-snapshot logic |
| `features.py` | past-only features + next-day label |
| `model/train.py`, `evaluate.py` | walk-forward training/eval, MLflow logging |
| `model/gate.py` | candidate-vs-incumbent quality gate, promote/reject/rollback |
| `drift.py` | feature-drift and performance-drift detectors |
| `agent/` | event loop, tool registry, decision policy, persistence, retry/backoff |
| `api/app.py` | `/health /ready /prediction/latest /metrics /agent/status` |
| `mock_market/` | my own server implementing the v1 contract (incl. malformed rows, corrections, drift) |
| `tests/` | data quality, leakage, contract, idempotency, promotion/fallback, drift trigger |

## 2. Phases

### Phase 0 — Bootstrap and plan  (0:00–0:15)
- Repo skeleton, `.gitignore`, `.env.example`, `Makefile` (`test`, `train`, `up`, `down`),
  `pyproject.toml`/`requirements.txt`, empty `DECISIONS.md`, `prompts.jsonl` started.
- **This file is commit #1.** Dev CSV goes in `data/raw/nvda.csv` (DVC-tracked, not in Git).
- Gate: plan pushed; `make test` runs (zero tests is fine).
- Marks: Planning 3 (+ process 2 accrues from commit discipline).

### Phase 1 — Data pipeline, validation, DVC  (0:15–0:45)
- Loader + normalizer (dtypes, ISO dates, sort). Validation per spec table: unique chronological
  dates, positive finite prices, `low <= open,close <= high`, volume non-negative integer.
  Output: clean rows + structured reasons (feeds `INVALID_DATA` abstention and
  `nvda_data_validation_failures_total`).
- Snapshot logic: canonical hash exactly as spec (`json.dumps(..., sort_keys=True,
  separators=(',',':'), ensure_ascii=False, allow_nan=False)`); merge rule = *current snapshot
  wins for the dates it covers; older valid history kept separately; drop/flag bad rows, never
  fabricate*.
- DVC: `dvc init`; track `data/raw/nvda.csv` (**v1**); produce a deliberately different **v2**
  (e.g. appended/trimmed or a documented perturbation) and commit both revisions with hashes
  in `evidence/data_versions.md`; remote = local directory remote exported/packaged so
  `dvc pull` is reproducible.
- Gate: unit tests for every validation rule and for hash stability; `dvc checkout` of both tags works.
- Marks: Data pipeline 10.

### Phase 2 — Features, model, leakage-safe evaluation  (0:45–1:25)
- Label `y_t = 1[close_{t+1} > close_t]`; last row unlabeled (never trained on).
- Features (all computed from rows `<= t`): lagged log returns (1,2,3,5,10,20), rolling
  volatility, volume z-score vs trailing window, range/close ratios, day-of-week. No look-ahead.
- Evaluation: expanding-window **walk-forward** with a 1-session purge between train and test;
  baseline = spec's grader baseline (historical UP fraction over <=60 labeled transitions,
  clipped to [0.05, 0.95]) so I measure what will be scored. Metrics: Brier (primary), log loss,
  accuracy, balanced accuracy, calibration.
- Candidates: regularised logistic regression (+ calibration) vs shallow gradient boosting.
  Pick on out-of-sample **Brier vs baseline**, not accuracy. Expect skill to be small; I will say
  so honestly in `DECISIONS.md` rather than overfit.
- Gate: leakage tests (shuffle future -> features at *t* unchanged; cutoff <= as_of; last row has
  no label) pass; saved model reloads and reproduces predictions bit-for-bit.
- Marks: ML design 15 (live 6 is earned later at replay).

### Phase 3 — MLflow lifecycle and promotion gate  (1:25–1:50)
- MLflow server (compose service, volume). Each training run logs params, metrics, DVC data hash,
  git SHA, model artifact, `model_sha256`. At least: initial run on v1 + subsequent run on v2.
- Model registry / alias (or an explicit `promotions.jsonl` if alias API is awkward) records which
  version serves; `model_manifest.json` (path, version, sha256, trained_through, dataset hash /
  DVC rev, MLflow run id, validation metrics).
- Promotion gate (pure function, unit-tested): candidate must beat incumbent Brier on the same
  chronological holdout by a fixed margin **and** not be worse than the baseline **and** have
  enough samples; otherwise reject and keep incumbent (= fallback). Rollback = point the alias
  at the previous version.
- Gate: `make train` works inside the container; both a promotion and a rejection are
  reproduced by tests.
- Marks: Lifecycle 10.

### Phase 4 — API, mock market, agent loop  (1:50–2:35)  *(largest phase)*
- Build `mock_market` first (contract v1: WAITING/OPEN/CLOSED/FINISHED, bars, predictions with
  201/200/409/422/429/503, agent-events, malformed rows, corrected earlier bar, distribution shift).
  It doubles as the offline test harness and the replay rehearsal.
- Agent: explicit state machine (`IDLE -> FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT|ABSTAIN ->
  SUBMIT -> RECORD`) with a policy that *chooses* among tools and logs every call to
  `agent_events.jsonl` (all action enums from spec). Poll at server `poll_seconds`, fall back to
  `POLL_SECONDS`. Verify `session_id/event_id/as_of` agree between session and bars; re-poll on mismatch.
- Persistence (SQLite on named volume): pending payload, receipt, event status, matured labels —
  restart must never change an accepted decision. Retry 429/503/transport within the deadline
  (honour `Retry-After`); 401/403/422/409 are logged, not blindly retried.
- Abstentions with proper `reason_code`: `INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`,
  `DRIFT_UNSAFE`. Ordinary uncertainty is never an abstention.
- Evidence path: separate worker uploads `POST /v1/agent-events` (DRIFT_CHECK for every event +
  failures/alerts/retrain/quality/promote/reject), unique `evidence_id`, persisted to
  `agent_receipts.jsonl`, retried until the evidence cutoff, never delaying a prediction.
- FastAPI: `/health /ready /prediction/latest /metrics /agent/status` per spec; all required
  Prometheus metric names exist and render before the first event.
- Replay mode refuses to start with missing credentials (clear error); offline mode needs none and
  never calls the instructor API.
- Gate: end-to-end offline run against the mock, including a mid-event crash/restart and a
  duplicate-poll, produces exactly one accepted submission per event.
- Marks: Agent 15, plus part of DevOps (boot/persistence).

### Phase 5 — Drift detection and automatic retraining  (2:35–2:55)
- Feature drift: PSI/KS on returns, volatility and volume, reference window vs recent window,
  minimum sample counts. Performance drift: rolling Brier/accuracy on *matured* labels vs the
  reference, minimum matured labels required. Malformed data is a **data-quality** event, not drift.
- Each new actionable alert -> `RETRAIN_REQUESTED` automatically. If labeled data is insufficient,
  record a blocked attempt and auto-resume when enough labels mature.
- Candidate -> quality gate (Phase 3) -> atomic hot-swap of the serving model or recorded rejection;
  provenance + fallback preserved; service keeps meeting deadlines during training
  (training off the polling thread; abstain/serve incumbent meanwhile).
- Gate: tests with synthetic shifted data prove both outcomes: a promoted candidate that is
  actually serving afterwards, and a rejected candidate with the incumbent untouched.
- Marks: Monitoring/adaptation 8 of 15 (drift 4 + retrain/gate/fallback 4).

### Phase 6 — Docker Compose and monitoring  (2:55–3:25)
- `Dockerfile` (slim, non-root, pinned deps), `compose.yaml`: app, mlflow, prometheus,
  alertmanager, grafana; named volumes for state/evidence/mlflow/prometheus/grafana; healthchecks;
  config from env only; `docker compose down` (no `-v`) keeps state; model reloads on restart.
- Prometheus scrape of `/metrics`; alert rules for data-quality failures and drift; Alertmanager
  Slack receiver reading the webhook from a runtime secret (mounted/env-substituted, never committed).
- Grafana provisioned dashboard: data quality, drift, predictions/submissions, latency, model lifecycle.
- Trigger a real alert -> Slack; keep **redacted** delivery evidence in `evidence/`.
- Gate: fresh `docker compose up --build -d` is healthy, dashboard shows live series, Slack message arrives.
- Marks: DevOps (Compose 6, hygiene 2) + Monitoring (metrics 4, Slack 3).

### Phase 7 — CI/CD  (3:25–3:45)
- GitHub Actions: on push/PR run lint + pytest; build the image; on `main`/tags publish a versioned
  image to GHCR using `GITHUB_TOKEN` (no registry secrets in source). Tag with version + short SHA.
- Gate: green run on `main`, package visible in GHCR (set visibility so the instructor can pull).
- Marks: DevOps CI 5 + publication 2.

### Phase 8 — Hardening, docs, submission  (3:45–4:00)
- Complete test matrix (data quality, date/label leakage, prediction contract, duplicates,
  promotion/fallback); `make test` passes on a fresh build.
- `README.md` (start/test/train/architecture/limitations incl. no guarantee of returns),
  `DECISIONS.md` (alternatives, risks, debugging, drift/gate rationale), `challenge.md`,
  `evidence/` export, `prompts.jsonl` with the reflection (what the AI got wrong and how I caught it),
  `submission.json` (all required keys), grant instructor read access, record final SHA.
- **Reserve:** the individualized engineering exercise arrives mid-lab; I will pause the current
  phase, answer it against *my* code with evidence in `challenge.md`, then resume.
- Bonus (only if >15 min spare): Minikube deployment with probes and an HPA/replica demo.
  Caveat: replay state is per-instance (SQLite + one decision per event), so scaling must be
  limited to stateless parts or documented as read replicas — flag this rather than fake it.

## 3. Rubric traceability

| Criterion (marks) | Where it is earned |
|---|---|
| Planning/process (10) | this file as commit #1, incremental commits, DECISIONS.md, challenge.md |
| Data + DVC (10) | Phase 1 |
| ML design/eval (15) | Phase 2 (+ replay skill later) |
| Model lifecycle (10) | Phase 3 |
| DevOps (15) | Phases 4, 6, 7 |
| Agent/orchestration (15) | Phase 4 |
| Monitoring/adaptation (15) | Phases 5, 6 |
| Testing (5) | tests written alongside each phase; finalised in Phase 8 |
| Prompt quality (5) | `prompts.jsonl`, written continuously, not reconstructed at the end |

## 4. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Dev CSV not available / format surprise | Phase 1 validator is the first thing run on it; synthetic fixture generator for tests so nothing blocks on the real file |
| Little predictive signal (daily direction is near-random) | Judge on Brier vs the grader's baseline; keep models small and regularised; document honestly; abstain only for unsafe data |
| Double submission after restart/crash | persist-before-send + SQLite unique key on `(session_id, event_id)` + test that kills the process mid-submit |
| Retraining blocks the poll loop and misses a deadline | train in a separate process/thread; always serve incumbent; deadline-aware submit |
| Malformed rows or a corrected earlier bar poison history | authoritative-snapshot merge, validation reasons, raw snapshot archived untouched |
| Thresholds judged "tuned after the fact" | constants fixed in code before the freeze, rationale committed in DECISIONS.md |
| Slack webhook leaks into Git/logs | secret only via runtime env; redaction helper tested; `.env` ignored |
| Windows Docker/line-ending issues | `.gitattributes` forcing LF, shell scripts run inside containers only |
| Running out of time | cut order: K8s bonus -> Grafana polish -> extra model candidates; never cut idempotency, evidence delivery or tests |

## 5. After the freeze (replay day runbook)

1. Fill the instructor `.env` (`DATA_MODE=replay`, URL, token, session id, Slack webhook). No source edits.
2. `docker compose up --build -d`; confirm `/ready`, `/agent/status`, Grafana, listener logs.
3. Do not intervene per event. Watch metrics only. After `FINISHED`, leave the stack up until the
   evidence cutoff so retrain-related evidence can still be delivered.
4. Export `evidence/` and receipts for the record.

## 6. Evolution log

| When | Change | Why |
|---|---|---|
| 0:00 | Initial plan (this commit) | Baseline before any code |
| 3:45 (Phase 8, partial) | Docs, submission tooling and prompt log built ahead of Phases 4-7; README marks those phases *pending* instead of claiming them | Phase 8 had no dependency on the agent/stack code for these parts; claiming unbuilt features would be unsupported by evidence |
| 3:45 (Phase 8, partial) | `verify_submission.py` made the gate for required files, `submission.json` keys, `.env` hygiene and secret scan; `challenge.md` left as a scaffold | The individualized exercise is issued by the instructor during the lab and must be answered from my own code |
| 3:50 (Phase 8, after Phase 4 + CI merged) | README status table moved Phase 4 and CI to working; drift wiring, Dockerfile, compose, monitoring, GHCR still marked pending; DECISIONS section renumbered D11 | Phase 4 owns D8; docs must match what is on main |
| 4:00 (Phase 8, after Phases 5 and 6 merged) | README updated for the real Compose stack, drift limitation and Slack bot-token path; secret scanner false positive on `type: Bearer` fixed | Docs must match main; the scan should have no exemptions |
