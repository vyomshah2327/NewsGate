# Data inventory (the `data/` folder is not in git)

Everything under `data/` stays on the local machine. The news is licensed, so it is never committed or shared.

| Path | Needed for | Source |
|---|---|---|
| `data/raw/fnspid/news_slim.parquet` | Round 2 | FNSPID, reduced by `scripts/prepare_fnspid.py` |
| `data/raw/fnspid/prices/` | Round 2 | FNSPID daily prices |
| `data/raw/metadata.csv` | Round 2 universe | `scripts/make_metadata.py` |
| `data/processed/scores_finbert.*` | Round 2 FinBERT cache | `scripts/score_finbert.py` |
| `data/sentimove_data/data/news/` | Round 3 news, 100 parquet files (Benzinga, shared by a teammate, not ours to redistribute) | input of `scripts/convert_sentimove_news.py` |
| `data/raw/round3/news/news_timed.csv` | Round 3 news in our format | `scripts/convert_sentimove_news.py` |
| `data/raw/round3/prices/`, `earnings.csv`, `instruments.csv`, `MANIFEST.txt` | Round 3 | `scripts/fetch_round3_data.py` (yfinance) |
| `data/processed/round3/scores_finbert.*` | Round 3 FinBERT cache | `scripts/score_finbert.py --config configs/round3_h1.yaml` |
| `data/external/Loughran-McDonald_MasterDictionary_1993-2025.csv` | Dictionary scorer | Loughran and McDonald |

Run outputs (panels, out-of-fold predictions) go to `outputs/`, also ignored by git. The small evidence files of each run are in `results/runs/`.

## Moved to `data/_to_delete_later/` (not needed; safe to delete)

* the 22 GB raw FNSPID news file `nasdaq_exteral_data.csv` (re-downloadable; `news_slim.parquet` is derived from it);
* price archive copies and split pieces used only to move files to the cloud (`prices_round2.tar.*`, `px4`, `px_fix`, `px_parts`, `px_xz`);
* the failed Alpaca free-plan trial (`round3_old_alpaca_trial`);
* the teammate's price bars, processed features and dictionary copy (`bars`, `processed`, `external` of the shared folder), which we do not use;
* the transfer bundle `_round3_bundle.tgz`.
