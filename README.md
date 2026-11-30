# NewsGate

NewsGate is a research project on one question: **when does financial news actually improve a forecast of tomorrow's stock risk beyond what past prices already show?**

It is a group project for DS3000/DS9000 (Introduction to Machine Learning, Western University) by Vyom Shah, Harshil Patel, and Harmit Patel. The product and dashboard name used in the proposal is SignalProof.

## What we are doing

1. **Data.** FNSPID (financial news linked to S&P 500 tickers) plus daily adjusted prices, market and sector benchmarks.
2. **Features.** Sentiment scores from three tools (FinBERT, VADER, and the Loughran and McDonald finance dictionary), news attention (article counts and changes), and event groups built from related headlines. Price features such as lagged returns, momentum, volatility, and volume.
3. **Target.** Whether the next trading day is a large-move day (absolute return above a 90th-percentile threshold learned from training data only).
4. **Models.** A historical-rate baseline, price-only, price plus attention, price plus sentiment, and price plus attention plus event and sentiment, using regularized regression and LightGBM.
5. **The gate.** A second-stage model that learns from earlier out-of-fold losses whether to use the price-only forecast, the news-enhanced forecast, or abstain.
6. **Testing.** Strictly chronological: nested, purged, expanding-window tests with past-only tuning, and an untouched final period. Metrics are Brier score (primary), AUROC, calibration, and risk-coverage curves, with date-block bootstrap confidence intervals and corrected tests for multiple comparisons.
7. **Dashboard.** A localhost app showing a stock and event timeline, price-only versus news-enhanced risk estimates, calibration, and a log of when forecasts were issued.

A null result (news adds nothing) is an acceptable and useful finding. Any gain would show association with price moves, not that news causes them, and this is not investment advice.

## Results so far

* **Round 2** (FNSPID, date-only timestamps, 523 tickers): no evidence that news improves forecasts of large moves. Holdout run once, none of 10 tests significant.
* **Round 3** (Benzinga news with exact times, 100 large US stocks, 2016 to 2025, predicting just before the open): holdout run once, none of 18 tests significant after correction. The primary test (overnight gap, all rows) improved the Brier score by 0.39%, interval including zero.
* **Exploratory, not confirmed**: predicting the overnight gap minus the market's gap shows a clear gain in cross-validation (about 0.9% on all rows, 4% on earnings and high-attention days). The holdout is spent, so this needs fresh data (2026 news) before it can be claimed.

**Round 4** (pre-registered in `docs/preregistration_round4.md`, run once on 146 days of fresh 2026 news from the Alpaca feed): the market-adjusted overnight gap idea was **not confirmed**. Primary test: news made the Brier score 0.38% worse (corrected p 0.21). Secondary: better on high-attention days (-5.3%), worse on earnings days (+23%, only 228 rows). 2026 was far more volatile than the training years, and the new feed covers more days with news, so the test is also affected by a change of regime and vendor. Commands:

```bash
python scripts/fetch_round3_news.py --provider alpaca --candidates configs/round3_universe.csv --start 2026-04-01 --out data/raw/round4/alpaca_2026
python scripts/make_round4_config.py --alpaca data/raw/round4/alpaca_2026/news_timed.csv
python scripts/score_finbert.py --config configs/round4_confirm.yaml     # incremental: only the new headlines
newsgate panel -c configs/round4_confirm.yaml
newsgate holdout -c configs/round4_confirm.yaml                          # exactly once
python scripts/report_round4.py
```

Tables are indexed in `results/README.md`. Data layout and what is not in git: `docs/data_inventory.md`. Plans and amendments: `docs/preregistration.md`, `docs/preregistration_round3.md`.

## Repository layout

| Path | Purpose |
|---|---|
| `docs/proposal.tex` | The two-page proposal |
| `configs/` | `default.yaml`, `synthetic.yaml`, frozen `round2_*` and `round3_*` configs, `explore_gap_excess.yaml` (exploratory only) |
| `results/` | Result tables, per-run evidence and logs (index in `results/README.md`) |
| `scripts/` | Data preparation, news download and conversion, FinBERT scoring, config generation |
| `src/newsgate/data/` | Sources (FNSPID, yfinance, synthetic), cleaning, trading calendar, timestamp alignment, sampling |
| `src/newsgate/sentiment/` | VADER, Loughran and McDonald, FinBERT scorers behind one interface |
| `src/newsgate/events/` | Headline clustering into events and novelty |
| `src/newsgate/features/` | Price, attention, sentiment and event feature blocks and the panel builder |
| `src/newsgate/models/` | Historical rate, logistic regression, LightGBM, tuning, Platt calibration |
| `src/newsgate/evaluation/` | Purged expanding-window splits, metrics, block bootstrap, Holm correction, comparisons |
| `src/newsgate/gate/` | The incremental-value gate, evidence labels, selective-risk tables |
| `src/newsgate/viz/` | The five report figures |
| `app/dashboard.py` | Streamlit dashboard (SignalProof) |
| `notebooks/` | Data audit, feature checks, results |
| `tests/` | Unit and end-to-end tests, including leakage checks |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"          # add ",nlp" for FinBERT and ",data" for yfinance
```

## Quick start (no downloads needed)

The synthetic world has a planted attention effect, so the whole pipeline can be exercised offline.

```bash
newsgate all --config configs/synthetic.yaml        # panel, cross-validation, gate, tables, figures
newsgate holdout --config configs/synthetic.yaml    # untouched final period, run once
newsgate dashboard --config configs/synthetic.yaml
pytest
```

Results are written to `outputs/<run name>/` (parquet panels, csv tables, `figures/`).
Setting `attention_effect: 0` and `sentiment_effect: 0` in `configs/synthetic.yaml` gives a pure null world, in which the study should find nothing.

## Running on the real data

1. Download `Stock_news/nasdaq_exteral_data.csv` (about 23 GB) and `Stock_price/full_history.zip` from Hugging Face (`Zihan1004/FNSPID`). Put the CSV in `data/raw/fnspid/` and the per-ticker price CSVs directly in `data/raw/fnspid/prices/`.
2. Download the Loughran and McDonald master dictionary into `data/external/` (we do not redistribute it).
3. Shrink the news file once (it drops the article bodies and summaries, and takes a while):
   `python scripts/prepare_fnspid.py data/raw/fnspid/nasdaq_exteral_data.csv data/raw/fnspid/news_slim.parquet`
4. Run `notebooks/01_data_audit.ipynb` against `configs/default.yaml`.
5. `newsgate all --config configs/default.yaml`, then `newsgate holdout --config configs/default.yaml` once the design is frozen.

Finding from the audit of a 30,000 row sample: FNSPID dates end in `UTC` and 99.9% sit at exactly 00:00:00, so they are dates without a time of day. The pipeline therefore uses each article only from the next trading day, which is the conservative rule.

## Round 2 (the pre-registered planned round)

`docs/preregistration.md` fixes the hypotheses, the ten tests and the decision rule before any result exists.
`configs/round2_h1.yaml` and `configs/round2_h5.yaml` are the frozen configurations (all 523 eligible tickers).

```bash
python scripts/make_metadata.py --news data/raw/fnspid/news_slim.parquet --prices data/raw/fnspid/prices --out data/raw/metadata.csv
python scripts/score_finbert.py --config configs/round2_h5.yaml      # one time, needs internet, resumable
for h in 1 5; do newsgate panel -c configs/round2_h$h.yaml && newsgate cv -c configs/round2_h$h.yaml; done
newsgate family -c configs/round2_h1.yaml -c configs/round2_h5.yaml --split cv
# only when the design is frozen, exactly once:
for h in 1 5; do newsgate holdout -c configs/round2_h$h.yaml; done
newsgate family -c configs/round2_h1.yaml -c configs/round2_h5.yaml --split holdout
```

FinBERT's weights come from Hugging Face, so scoring is a separate step. It writes `scores_finbert.parquet` into
`data.cache_dir` (`data/processed` by default) and the pipeline reads it from there without loading the model.

## How leakage is controlled

- News published at or after 16:00 US/Eastern, on weekends or on holidays is used from the next trading day. Date-only timestamps are used from the next trading day strictly after the date.
- Every feature is computed from past data only. A test checks that features do not change when the future is deleted.
- Large-move thresholds, tuning and calibration use training rows only. Validation is expanding-window with a purge gap of at least the horizon, and the gate only learns from earlier folds whose outcomes were already known.
- The final holdout is never used during development.

## Caveats

- Pipelines for the real FNSPID files, yfinance and FinBERT have not yet been run end to end; only the synthetic path is tested.
- A positive result would show association with large moves, not that news causes them. A null result is a valid finding. This is not investment advice.
- On the small synthetic world the gate does not beat the simple abstention controls; we report that as is.


## Round 3: timed news (pre-registered)

Round 2 found no evidence that news helps, and the main suspected reason is that FNSPID has dates but no
times. Round 3 repeats the test with news that carries exact publication times, predicting just before the
09:30 ET open so that overnight and pre-market news is available in time. The plan is in
`docs/preregistration_round3.md` (committed before any round 3 data was analysed) and the data steps are in
`docs/round3_data_guide.md`.

```bash
# news: the shared Benzinga files (Amendment 2). The free Alpaca plan has no history before about April 2026.
python scripts/convert_sentimove_news.py --news-dir data/sentimove_data/data/news
python scripts/fetch_round3_data.py --tickers-file configs/round3_tickers.txt --start 2015-06-01   # prices and earnings (yfinance)
python scripts/build_fixed_universe.py                   # liquidity terciles for the fixed 100 tickers
python scripts/make_round3_configs.py                    # writes round3_h1, round3_h5 and round3_gap1 (Amendment 1)
python scripts/score_finbert.py --config configs/round3_h1.yaml
newsgate panel -c configs/round3_h1.yaml && newsgate cv -c configs/round3_h1.yaml
newsgate panel -c configs/round3_h5.yaml && newsgate cv -c configs/round3_h5.yaml
newsgate panel -c configs/round3_gap1.yaml && newsgate cv -c configs/round3_gap1.yaml
newsgate family -c configs/round3_h1.yaml -c configs/round3_h5.yaml -c configs/round3_gap1.yaml --split cv --spec round3
# freeze the configuration, then run the holdout exactly once per configuration
newsgate holdout -c configs/round3_h1.yaml && newsgate holdout -c configs/round3_h5.yaml && newsgate holdout -c configs/round3_gap1.yaml
newsgate family -c configs/round3_h1.yaml -c configs/round3_h5.yaml -c configs/round3_gap1.yaml --split holdout --spec round3
```

New in the code: `target.origin: open` (open-based timing and open-to-close targets), the `timed` data source,
earnings calendar features (`cal_`, part of the baseline), event-type tags (`tag_`), and the round 3 family of
18 tests (three targets, Amendment 1) in `newsgate.evaluation.family3`.
