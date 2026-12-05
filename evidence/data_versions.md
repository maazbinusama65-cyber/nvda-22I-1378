# Data versions (DVC)

Remote: `dvc-remote/` inside this repository (packaged cache), so `dvc pull` needs no external storage.

| Version | Path | Rows | Date range | DVC md5 | Canonical SHA-256 (spec reference serialisation) |
|---|---|---|---|---|---|
| v1 | `data/raw/nvda.csv` | 1259 | 2013-02-08 .. 2018-02-07 | `42b763422347afac23e5491c4f9b03a7` | `6037638e0fd9636d2809a520d7210c8c74c55f47d76f0d87f249b85ff44acbd8` |

Source: instructor-supplied multi-ticker file (`all_stocks_5yr.csv`); the `NVDA` rows were extracted and the
`Name` column dropped. Validation: 0 issues. Gaps longer than 4 calendar days: none.

Reproduce: `dvc pull` after a fresh clone, or delete `data/raw/nvda.csv` and `.dvc/cache`, run `dvc pull`,
and compare the md5 above (verified 2026-12-05).

| v2 | `data/sim/nvda_v2.csv` | 1409 | 2013-02-08 .. 2018-09-05 | `63a7328c5cfa770afd31878d8ba6a0ad` | see `evidence/promotions.jsonl` (`data_sha256` of the REJECT record) |

v2 is the "changed snapshot": the 1259 real v1 rows plus **150 SIMULATED sessions** (2x volatility, negative drift,
lower volume; `scripts/make_v2_snapshot.py`, `nvda.data.synth.shifted_continuation`). It is not market data and is
used only to exercise the lifecycle and, later, drift detection. It is never used to train the serving model.

Lineage evidence (MLflow experiment `nvda-direction`, store under `state/mlruns`, not committed):
- run 1, data v1 -> candidate `shrunk_c0.01_l0.25`, gate PASSED, promoted as `nvda-v1`
- run 2, data v2 -> same candidate, gate WORSE_THAN_BASELINE, rejected; `nvda-v1` kept serving
Both runs are linked to their audit records by `mlflow_run_id` in `evidence/promotions.jsonl`.
