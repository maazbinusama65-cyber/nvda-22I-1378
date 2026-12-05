# Data versions (DVC)

Remote: `dvc-remote/` inside this repository (packaged cache), so `dvc pull` needs no external storage.

| Version | Path | Rows | Date range | DVC md5 | Canonical SHA-256 (spec reference serialisation) |
|---|---|---|---|---|---|
| v1 | `data/raw/nvda.csv` | 1259 | 2013-02-08 .. 2018-02-07 | `42b763422347afac23e5491c4f9b03a7` | `6037638e0fd9636d2809a520d7210c8c74c55f47d76f0d87f249b85ff44acbd8` |

Source: instructor-supplied multi-ticker file (`all_stocks_5yr.csv`); the `NVDA` rows were extracted and the
`Name` column dropped. Validation: 0 issues. Gaps longer than 4 calendar days: none.

Reproduce: `dvc pull` after a fresh clone, or delete `data/raw/nvda.csv` and `.dvc/cache`, run `dvc pull`,
and compare the md5 above (verified 2026-12-05).

v2 (the changed snapshot) is deliberately not created yet: it is needed for the second MLflow run in
Phase 3, where it will be produced and documented with its own hashes.
