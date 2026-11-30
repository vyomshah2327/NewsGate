# Pre-registration: round 4 ("confirmation on fresh 2026 news")

Dated 2026-11-29. Written before any 2026 news has been downloaded and before any model has seen a 2026 row.

## 1. Why this round exists

After Round 3 (docs/preregistration_round3.md) the holdout was spent: no test was significant after Holm
correction. An exploratory cross-validation run afterwards (`configs/explore_gap_excess.yaml`,
`results/explore_gap_excess_cv.csv`) found that predicting the overnight gap minus the market's own gap shows a
clear gain from news (about 0.9% lower Brier score on all rows, about 4% on earnings reaction days and
high-attention days). That idea was chosen after seeing earlier results and partly guided by a teammate's
project, so it is exploratory. This round tests it once on data that no earlier step has touched.

## 2. Data

* **Training news:** the Round 3 Benzinga files, 100 tickers, 2016-01-02 to 2025-12-31 (unchanged).
* **Fresh test news:** the Alpaca market data news feed for the same 100 tickers, from 2026-05-01 to the
  download date. The free plan holds no news before about 2026-04-29, and its source field reads `fiscal.ai`,
  not Benzinga. This is a different vendor, so the test also asks whether the gain carries over to another news
  feed. A failure is therefore ambiguous: it could mean no effect, or an effect that does not transfer.
* **Prices and earnings:** the Round 3 yfinance files, which already run to November 2026.
* **Gap in coverage:** panel rows from 2026-01-01 to 2026-04-30 are dropped, because there is no news for them.
* The company-specific filter (articles tagged with at most 5 tickers) applies to both sources.

## 3. Target, models, split

* Target `gap_excess`: absolute overnight log move of the stock minus the benchmark's (SPY) overnight log move,
  labelled large above the ticker's 90th percentile learned on training rows only. Prediction just before the 09:30
  ET open with news up to 09:30, as in Round 3.
* Models: logistic regression, feature sets `price_only` (price + earnings calendar) and `price_news`, exactly as
  in Round 3. The gate and the tags set are not used.
* Training: every date before 2026-05-01, minus a 5-day purge. Test: every date from 2026-05-01. Run once.
* Metric and test: Brier score, paired moving-block bootstrap (2000 resamples, block 10, seed 0).

## 4. Tests and decision rule

Three tests, Holm-corrected over the three: **G1 (primary)** price + all news against price only on all rows;
G2 the same on earnings reaction days; G3 the same on high-attention days.
The primary hypothesis is confirmed only if G1 has Holm p < 0.05, a negative mean difference and an interval
that excludes zero. G2 and G3 are reported either way. Wide intervals are reported as inconclusive. No
change to the design after the run, and no second run.

## 5. Limitations known in advance

About 7 months (roughly 150 trading days) of test data, so power is limited: the effect seen in cross-validation
is about 0.001 in Brier score. Vendor change (see section 2). Earnings reaction days will be few (about 100 to
200 rows). Large, heavily covered companies only. The attention features (news counts against a stock's own
past) are computed from Benzinga history and then applied to a different feed, so they may be shifted.

## 6. Deviations log

(none so far)
