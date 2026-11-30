# Results index

All numbers quoted in the report come from these files. Large prediction files are not in git (see `docs/data_inventory.md`).

| File | What it is | Status |
|---|---|---|
| `round2_stageA_family_cv.csv` | Round 2, first stage, cross-validation, 6 tests | Pre-registered |
| `round2_stageB_family_cv.csv`, `round2_stageB_family_holdout.csv` | Round 2 final, FNSPID, 10 tests, holdout run once | Pre-registered, null result |
| `round3_family_cv.csv` | Round 3 (timed Benzinga news, 100 tickers), 18 tests, cross-validation | Pre-registered (Amendments 1 and 2) |
| `round3_family_holdout.csv` | Round 3 holdout, run once; no test significant after Holm correction | Pre-registered, null result |
| `explore_gap_excess_cv.csv` | Exploratory: overnight gap minus the market, cross-validation only. The holdout is spent | NOT confirmatory |
| `round4_confirmation.csv` | Round 4: one test on fresh 2026 news (Alpaca feed, 146 trading days). Primary (G1) not confirmed | Pre-registered, run once |
| `runs/<run>/` | Frozen config, per-fold fit log and holdout summaries of each run | Evidence |
| `logs/` | Console logs of the Round 3 and exploratory runs | Evidence |

Columns of the family tables: `mean_diff` is challenger minus baseline Brier (negative means news helped), `relative_change_pct` is that as a percentage of the baseline, `ci_low` and `ci_high` the block-bootstrap interval, `p_holm_family` the Holm-corrected p-value across the whole family.
