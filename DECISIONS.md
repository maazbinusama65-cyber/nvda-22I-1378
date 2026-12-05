# DECISIONS.md

Running record of choices, alternatives, risks and what was learned. Newest sections last.

## D1. Data validation rejects, never repairs (Phase 1)
- Rows violating the spec table (non-positive/non-finite prices, `open/close` outside `[low, high]`, negative
  or fractional volume, bad ISO date, null fields) are dropped with a structured reason. Nothing is imputed.
- Duplicate dates: identical copies collapse (warning); conflicting copies are all dropped (error), because
  there is no safe way to pick the right one. A duplicate with one malformed copy is also dropped.
- Authoritative snapshot: for every date a snapshot mentions, the snapshot wins, even if its row is malformed;
  older history is kept only for dates the snapshot does not mention. A malformed latest row is excluded,
  not silently "repaired" from stale history.
- `data_sha256` hashes the *received* snapshot (including rows we later reject), using the spec's reference
  serialisation. Alternative considered: hashing the cleaned frame; rejected because the spec defines the hash
  over received bars.

## D2. Dev dataset and DVC (Phase 1)
- Dev data = NVDA rows of the instructor's multi-ticker file, `Name` column dropped: 1259 rows,
  2013-02-08..2018-02-07, zero validation issues. Tracked with DVC; remote is a directory inside the repo
  (`dvc-remote/`), so a fresh clone can `dvc pull` without external storage.
- Nothing may hardcode dates or row counts: the private replay continues after this file ends.
- `.gitattributes` pins LF and marks DVC objects binary; without it a Windows checkout rewrites line endings
  and the md5 no longer matches.
- The second ("changed") data version is deferred to Phase 3 where the second MLflow run needs it.

## D3. Leakage-safe design (Phase 2)
- Features at row t use rows <= t. Rolling statistics are computed per window, not incrementally, so a value
  is bit-identical whether computed on `bars[:t+1]` or on the whole history. Tests prove this and were
  mutation-checked (a feature peeking one day ahead makes 4 of them fail).
- Label of row t = close(t+1) > close(t); ties DOWN; the final row has no label and is never trained on.
- Walk-forward is expanding-window, 21-row blocks, refit every block. The training cutoff (latest label date)
  is checked against the first prediction date on every fold and raises `LeakageError` if violated.
  With a 1-session horizon the label of the last training row is the first test session's close, which is
  known at that close, so no extra embargo is needed.
- Holdout: last 250 labelled rows (user-approved). Model selection uses only rows before it; the holdout is
  scored once per candidate afterwards and only the chosen model is the headline result.

## D4. Model selection rule and the Phase 2 finding
- Metric: Brier (what the grader uses), log loss and accuracy as context. Selection rule fixed before running:
  lowest mean walk-forward Brier, then the simplest model within one block-SE of the best.
- Result: **no feature-based model beat the historical UP rate** out of sample on the selection region
  (logistic and boosted were worse than the base rate; heavy shrinkage toward the base rate only tied it).
  Daily direction is close to a coin flip; the base rate here is 54% UP, so even "always UP" gets ~56% accuracy.
- The grader baseline (60-label window, clipped) is itself noisy, so most of the measured "skill" is simply
  being steadier than that baseline, not predicting direction. This must not be presented as directional skill.
- Commercial limitation (also for README): the service reports calibrated probabilities near the base rate, not
  a trading edge. No guarantee of returns.
- Open decision (owner: user): whether the serving model must be a feature-based model (so drift-triggered
  retraining is meaningful) or whether the null model may serve. See the Evolution log in PLAN.md.

## D5. Independent review of Phase 2 and what it changed
Review found no leakage and no CRITICAL/HIGH issues. Fixed: the holdout is now scored only for the chosen
model (earlier the script scored all 12 candidates, a visible peek); selection stops one row before the
holdout because that row's label is the first holdout session's close; `load_model` takes an
`expected_sha256` pin and loads from the exact bytes it hashed (the sidecar manifest alone only detects
corruption); NaN metrics are written as JSON `null`.

Carried into later phases (not bugs today):
- **Phase 4:** the saved model is fit on all rows, so `trained_through` is the last bar date. A replay must
  never serve it for an earlier `as_of`; the serving path must check `trained_through <= as_of` and retrain
  on `bars[:as_of]` otherwise.
- **Phase 4/6:** a pickle is tied to its scikit-learn version. On a library-version mismatch with the
  manifest, fall back to retraining instead of loading; never assert identical model hashes across retrains.
- `BaseRate(60)` is refit every 21 rows in evaluation while the grader baseline updates daily, so its
  walk-forward score slightly understates a daily-refit version. Matters only if serving retrains per day.

## D6. Serving model: feature-based, chosen after seeing results
The pre-registered rule picked `base_rate_all`. I instead serve `shrunk_c0.01_l0.25` (logistic regression shrunk
75% toward the base rate) so that drift-triggered retraining changes something real. This is a **post-hoc
requirement, not something the rule found**. Evidence it costs nothing measurable: on selection it was within
one SE of the winner (Brier 0.2483 vs 0.2481); on the holdout it scored 0.2461 vs 0.2468. Both are far inside
noise; neither shows directional skill. The null model stays available as a fallback candidate.

## D7. Promotion gate (frozen in `nvda.model.gate.FROZEN_GATE`)
A candidate is fitted on all rows before the most recent 120 labelled rows, then scored with the incumbent and
the grader baseline on those same 120 rows. Promote only if ALL hold:
- at least 100 scored rows and at least 250 training rows before the holdout (else no decision: BLOCKED);
- candidate Brier beats the incumbent's by at least 0.0005 (about 0.2% of the 0.25 coin-flip loss), so noise
  alone does not cause model churn;
- candidate Brier is no worse than the grader baseline's;
- metrics are finite.
The first model has no incumbent and only has to match the baseline. A rejected candidate leaves the incumbent
serving (that is the fallback); `ModelRegistry.rollback` restores the previous version. If the incumbent had
already seen some holdout rows its score is flattered, which makes promotion harder, never easier.
Every outcome (PROMOTE / REJECT / BLOCKED / ROLLBACK) is appended to `promotions.jsonl` with the MLflow run id,
data hashes and the full gate measurements. `current.json` pins the serving model's SHA-256 so swapping the file
and its sidecar manifest is detected on load.

## D8. Agent policy, safety rules and frozen constants (Phase 4)
- **Abstain only when unsafe.** `INVALID_DATA`: the as-of bar is missing/malformed, or any validation *error* falls inside
  the feature look-back (61 rows) or has no usable date. A malformed row older than that does not abstain: it cannot
  change today's features. `INSUFFICIENT_DATA`: the as-of feature row is incomplete (<60 clean rows).
  `MODEL_UNAVAILABLE`: no registry model and no fallback could be fitted, or the model returned a non-finite probability.
  `DRIFT_UNSAFE`: drift statistic >= 3x its own threshold (`policy.EXTREME_DRIFT_FACTOR`, frozen in code). Below that the
  incumbent keeps predicting with `drift_detected=true` while the retrain runs off the polling path.
  Ordinary uncertainty (probabilities near 0.5) is never an abstention.
- **One decision per event.** The envelope is inserted into SQLite (`PRIMARY KEY(session_id, event_id)`, `INSERT OR IGNORE`)
  before any network call; every retry and every restart resends the stored bytes. 2xx without `receipt_id` is not
  "accepted". 401/403/404/409/413/422 are terminal (logged, never retried); 429/5xx/transport retry until the event
  deadline, honouring `Retry-After`. Verified by crash-before-send and crash-after-send restart tests.
- **Serving guard (from D5).** The registry model is used only if `trained_through <= as_of` and sklearn/numpy/pandas versions
  match the manifest; otherwise a fallback is fitted on the visible bars and stored under `state/fallback/` with a real hash.
- **Evidence is a separate path.** The agent only writes to a durable outbox; `EvidenceWorker` uploads from its own thread,
  retries transients, and expires items after `evidence_deadline_utc`. A broken evidence endpoint cannot delay a prediction.
- **Offline.** `DATA_MODE=offline` uses an in-process `OfflineSource` (one OPEN event for the CSV's last bar, next weekday as an
  explicit approximation); it opens no sockets and sends no central evidence.
- **Retraining ownership.** The agent calls the injected `Retrainer` on a single worker thread, records
  RETRAIN_REQUESTED/TRAIN/QUALITY_CHECK/PROMOTE|REJECT, reloads the registry on promotion, and re-requests a blocked
  attempt with its original trigger on later events.

## D9. Drift detection thresholds (Phase 5, frozen in `nvda.drift`)
Feature drift compares the newest 60 sessions with the 250 before them on three series: daily log return,
20-session rolling volatility and log volume. A feature "drifts" only if PSI >= 0.25 (quintile bins from the
reference; the conventional "significant shift" cut-off) AND a two-sample KS test rejects at p < 0.001. Drift is
raised when >= 2 of the 3 drift AND the daily return is one of them. Minimum samples: 150 reference / 40 recent.
- Why this shape: calibrated only on *stable* data, never on the shifted scenario. Rolling volatility is a
  20-session average, so 60 rows hold ~3 independent values; its PSI was above 0.25 almost everywhere on both real
  and synthetic stable data (null false alarms), and real volume is non-stationary (it quadrupled in 2017), so
  neither is trustworthy alone. Daily returns are close to iid, so they give an honest null; requiring them (plus
  one corroborating series) removed all false alarms. Measured: 0 alarms over ~2,400 evaluation points
  (317 on real v1 data every 3 sessions, 6 seeds x 397 synthetic), return PSI never above 0.54 there (KS vetoes it).
- Cost, stated plainly: detection needs ~60 sessions of the new regime and fades once the shift fills the
  reference window (the retrain is what resolves it). A slow volatility-only creep is not alarmed.
- Performance drift: Brier of the newest 60 *matured* predictions (target date <= latest bar; non-finite
  probabilities and non-0/1 outcomes ignored) vs the Brier of the older matured predictions (>= 60 of them), else
  the coin-flip 0.25. Alert when it is worse by >= 0.03 (~12% of 0.25; noise at n=60 is roughly 0.01-0.02).
  Fewer than 60 matured labels: no verdict. Malformed rows never arrive here (dropped by `validate_records`), so
  they cannot cause drift; they are a data-quality event.
- None of these numbers were tuned to the test scenario (`shifted_continuation`: 2x volatility, negative drift),
  which is far outside them.

## D10. Retrain controller policy (Phase 5, `nvda.retrain`)
- One alert *episode* = consecutive polls with `detected=True`. Only the first poll of an episode starts a
  retrain (`handle_drift`); a repeated evidence id or a call while training runs reuses the existing result.
  A rejected or failed run is not retried within the same episode (retrying cannot change a gate verdict on
  the same data and would churn the audit log); it can recur on the next episode.
- A BLOCKED attempt (too few labelled rows, decided by `run_training_cycle`) is remembered with its original
  evidence id and resumed by the next poll once `rows - holdout >= min_train_rows`, even if the alert has cleared.
- Training runs on a single worker thread over a copy of the bars; the polling thread only reads the registry,
  and the swap is the registry's atomic `current.json` replace, so the agent keeps serving the incumbent and
  meeting deadlines. `request()` (the port) blocks for the final outcome and must be called off the polling
  thread; `start()`/`handle_drift()` return a Future immediately.
- Evidence: every attempt appends one line to `<registry>/retrains.jsonl` (trigger evidence id, data hash, label
  cutoff, candidate/incumbent/baseline Brier, gate measurements, outcome, versions serving before/after, MLflow
  run id). An exception becomes outcome `failed` with the error text, never a silent success.
- Tests that need a fixed gate outcome relax only the noise-sensitive gate criteria, as `test_lifecycle.py` does.

## D11. Phase 8: submission tooling and documentation honesty (partial; closing section is added after Phases 4-7 merge)
- The README states a per-area status (working vs pending) rather than describing the planned system as built, and
  states the D4/D6 findings (no directional edge, post-hoc serving model) as limitations.
- `verify_submission.py` treats missing required files, missing `submission.json` keys, a non-ignored or tracked `.env`,
  a malformed prompt log and any secret-shaped string in tracked files or `evidence/` as failures. An unfilled
  `challenge.md` and missing replay evidence are warnings (`--strict` makes them failures), because that evidence only
  exists after a run. Matched secret values are never printed.
- Test fixtures that look like tokens are assembled at runtime, so the scan has no exemptions and still passes.
- `prompts.jsonl` P002-P009 are reconstructions from git history and these notes, and say so in each `prompt` field;
  the original prompt text was not retained. They record only work that happened, including defects found in
  AI-written code (see P005, P009).
- Update after Phase 4 and CI merged: `export_evidence.py` was run once against a real `python -m nvda.api` session
  talking to the mock market (3 events). It exports the three agent logs, `snapshots/<session>/`, and the serving
  model's manifest read from `registry/current.json` -> `versions/<v>/model.json` (the agent writes no
  `model_manifest.json`). That output used simulated data and is deliberately not committed as replay evidence.
- Scanner false positive (found when Phase 6 merged): the bearer-token pattern let whitespace include a newline, so the
  Alertmanager config line `type: Bearer` followed by `credentials_file:` matched. The separator is now spaces or
  tabs only, with a regression test, instead of exempting `monitoring/` from the scan.
