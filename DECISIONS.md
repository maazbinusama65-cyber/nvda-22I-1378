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
