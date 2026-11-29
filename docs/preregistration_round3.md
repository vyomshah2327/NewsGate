# Pre-registration: round 3 ("timed news")

Written and committed before any round 3 data has been analysed. The git history is the timestamp.
Anything not listed here is not part of the confirmatory analysis.

## 1. Why this round exists

Round 2 (523 companies, 2012 to 2023, FinBERT, VADER and Loughran and McDonald, horizons of 1 and 5
sessions) found no evidence that news improves forecasts of large moves beyond price history. The
primary test had a mean Brier difference of -0.000033 and a Holm-adjusted p of 0.104. All ten
holdout differences had the same small negative sign.

The main suspected reason is the data, not the models. FNSPID dates carry no time of day for 98.6 to
99.9 percent of articles, so every article had to be used from the next trading day, usually after the
market had reacted. Round 3 tests whether news helps when it can be used on time. It differs from
round 2 in these ways, all chosen after seeing round 2 and disclosed here:

1. News with real publication times, from a library data source (section 2).
2. A prediction time of just before the market opens (section 3), so that overnight and pre-market
   news is available before the move it may explain.
3. A fairer baseline that knows the scheduled earnings calendar (section 4), so news is not credited
   for merely revealing that an earnings announcement is due.
4. Earnings reaction days, a small-company group and event-type tags (section 5).
5. A new period of data that no model of ours has seen. The 2012 to 2023 holdout is not reused.

## 2. Data and universe

* **News:** timestamped company headlines exported from a library source. Window: from the earliest date
  the export covers (target 2022-01-01, minimum 2024-01-01) to the last full trading day of the
  export. The source, the export date and a checksum are recorded in `data/raw/round3/MANIFEST.txt`
  before any modelling.
* **Prices:** daily open, high, low, close, adjusted close and volume from yfinance (downloaded by
  `scripts/fetch_round3_data.py`), SPY as the market benchmark.
* **Earnings calendar:** announcement times from yfinance, converted to a before-open, after-close or
  during-hours flag. Rows with no time of day are used with both possible reaction days (section 4).
* **Candidates:** the 180 tickers in `configs/round3_candidates.csv`. They are the 60 companies with the
  most distinct news days in 2012 to 2023 inside each of three liquidity groups (thirds of the round 2
  universe ranked by average dollar volume, a rough proxy for size). That list was fixed from FNSPID counts
  alone, before any round 3 data or result existed.
* **Universe rule:** for each group, take candidates in rank order and keep the first 34 (small),
  33 (mid) and 33 (large) that satisfy all of:
  1. instrument type `EQUITY` (excludes ETFs, funds and commodity pools);
  2. a price series from the window start to within 5 days of the window end, with at least 95 percent
     of the benchmark's trading days;
  3. at least 200 timed articles in the window;
  4. at least 80 percent of the earnings announcements expected for the window.
  The rule is applied by `scripts/select_round3_universe.py`. No ticker is added or removed by hand. If fewer than 100
  candidates qualify, all that qualify are used and the group sizes are reported.
* **Data inspection allowed before the run:** row counts, tickers, date ranges, share of missing
  timestamps and missing prices. **Not allowed:** any model output, or any look at the relation between
  news and returns, until the configuration is frozen.

## 3. Timing and targets

* **Prediction time:** just before the 09:30 ET open of trading day `t`. Price features use information
  up to the close of day `t - 1`. News features use articles published before 09:30 ET on day `t`
  (after the previous day's cutoff), plus the usual rolling history. An article published at or after
  09:30 ET, or on a non-trading day, is used from the next trading day.
* **Target:** the absolute log return from the adjusted open of day `t` to the adjusted close of day
  `t + h - 1` exceeds that ticker's 90th percentile, estimated on training rows only (global fallback for
  short histories). Horizons: `h = 1` (the open to close return of day `t`) and `h = 5`.
* Labels that span an abnormally long stretch of calendar time are missing, as in round 2.

## 4. Models and validation

* Logistic regression with inner chronological tuning and Platt calibration, and the historical-rate
  baseline. LightGBM is not used.
* **Baseline ("price_only"):** price features plus calendar features computed from the scheduled
  earnings dates: whether day `t` is an earnings reaction day, whether one falls inside the target window,
  and the capped number of trading days to the next and since the last reaction day. The reaction day
  of an announcement is the same trading day if it is before the open, the next trading day if it is
  after the close, and for an unknown time both days.
* **Challenger sets** add news to the baseline: `price_attention` (attention features), `price_sentiment`
  (sentiment from VADER, Loughran and McDonald and FinBERT on the headline), `price_news` (attention,
  sentiment, event-cluster novelty and event-type tags together), and `price_tags` (event-type tags only).
  Event-type tags are fixed keyword rules (earnings, guidance, mergers and acquisitions, analyst
  actions, legal and regulatory, products, management, dividends and buybacks) in
  `src/newsgate/events/tags.py`, fixed before any round 3 result.
* **Validation:** expanding window on unique dates, at least 252 training days, test blocks of 63
  days, a purge gap of 5 days (`h = 1`) or 10 days (`h = 5`), and the last 20 percent of dates held out.
* **Intervals and p-values:** paired moving-block bootstrap over dates, 2000 resamples, block length 10
  (`h = 1`) or 20 (`h = 5`), seed 0. Metric: Brier score. Difference is challenger minus baseline, so
  negative means news is better.

## 5. The family of tests (12 in total, 18 after Amendment 1)

For each horizon `h` in {1, 5}, against the logistic `price_only` baseline:

| Test | Comparison | Rows |
|---|---|---|
| G1 | `price_news` | all rows |
| G2 | `price_news` | earnings reaction days (`cal_reaction_today = 1`) |
| G3 | `price_news` | high-attention days (news today and `att_surprise >= 1.0`) |
| G4 | `price_news` | small liquidity group |
| G5 | `price_tags` | all rows |
| G6 | the gate (news, price or abstain) | rows where the gate has history |

That is 6 tests per horizon and 12 in total. Holm correction is applied across all 12 together, at
alpha = 0.05. Subsets are evaluated on the same out-of-fold predictions, with no refit.

**The single primary test is G2 at `h = 1`**: does news add to the calendar-aware baseline on earnings
reaction days, when news published before the open is available. It was chosen because scheduled
announcements are the clearest case for news that arrives before the open. It is also reported on its
own, uncorrected, next to the family.

## 6. Decision rule

* Cross-validation is development evidence. The confirmatory evidence is the single holdout run.
* A claim that "news improves forecasts" (or "on earnings days") requires a Holm-adjusted p below 0.05,
  a negative mean Brier difference in the holdout, the same sign in cross-validation, and a 95 percent
  interval for the holdout difference that excludes zero.
* The same applies to a claim about the gate or about a subgroup.
* Anything else is reported as "no evidence of improvement". A subset with a wide interval, which is
  expected for earnings days because there are few of them, is reported as **inconclusive**, not as
  evidence that news does not help.

## 7. Rules for the run

1. The data manifest is written before any model is run.
2. The holdout is run exactly once per horizon, after cross-validation and with the configuration frozen.
3. No variant that is not listed here is added after seeing results. If one is explored it is labelled
   exploratory, kept out of the family, and not used to support a claim.
4. All results are reported, including every null result, with the confidence intervals.
5. Bug fixes that do not change the specification are allowed and are logged below. Changes to the
   specification are not.

## 8. Limitations known in advance

* **Few earnings events.** A holdout of about ten months gives roughly 300 to 400 earnings days across
  100 companies, so only large effects can be detected there.
* **Survivor bias.** The candidates are companies that traded through 2023. Companies that vanished
  before 2024 are replaced by the rule, so the sample leans towards survivors.
* **Earnings timing from a free source.** yfinance earnings times may be wrong for some announcements.
  Unknown times use both possible reaction days, which blurs the earnings subset a little.
* **Vendor coverage differs by company.** Some companies have far more stories than others, and the same
  story may appear several times from different outlets. The pipeline removes exact duplicates only.
* **Headline only.** Article text is not used in this round.
* **Liquidity groups are a proxy.** They come from dollar volume, not market value.

## 9. Deviations log

See Amendment 1 below. No other deviations so far.

## 10. Amendment 1 (dated 2026-11-29)

**Timing of this amendment.** Written on 2026-11-29, before any Round 3 news data has been downloaded,
scored or analysed. The Round 3 price and earnings files exist, but no model has been fitted on them.

**What we learned from outside and must disclose.** A teammate's separate project (SentiMove) reports, on
his own 100 stocks and Benzinga news from 2020 to 2026, a gain from news that is largest for the overnight
move. We have seen his summary results. They may have influenced this amendment, so the new primary test
below should be read as informed by them. They are not evidence for our own data, and our universe may overlap with his.

**Changes.**

1. **New target "gap".** The overnight move: absolute log of the adjusted open of day t over the adjusted
   close of the previous session, labelled large when above the ticker's 90th percentile (training rows
   only). Prediction time and news cutoff are the same as before (just before 09:30 ET). Horizon 1 only.
   Missing when the previous session is more than 5 calendar days earlier.
2. **Company-specific news.** Articles tagged with more than 5 tickers are dropped (round-ups and lists).
   The download records the tag count as `n_symbols`; a news file without it is refused.
3. **News source.** Benzinga headlines through the Alpaca market data API (free account, exact times).
   Finnhub, Alpha Vantage and Polygon stay available as fallbacks. News is licensed and stays out of git.
4. **No universe exclusion.** The universe rule is applied to the candidate list exactly as written, with no
   exclusion of any project's tickers. Some chosen companies may also appear in the teammate's project, so
   Round 3 is not fully independent of the results we have seen. This is a stated limitation.
5. **Family of 18 tests.** The six tests G1 to G6 are run on three targets (session 1, session 5, gap 1).
   Holm correction is applied across all 18. Models, features, validation settings, decision rule and the
   once-only holdout are unchanged. The gap configuration uses purge 5 and block length 10.
6. **New primary test.** G1 (price + all news against price only, all rows) on the gap target, replacing
   G2 at horizon 1. Reason: the gap is the target where an effect is best supported by prior work, and
   all rows gives the most statistical power. The earlier primary becomes one of the 18.

**Unchanged.** Nothing in the holdout has been looked at. A wide interval is still reported as inconclusive
and a null result is still reported as a null result.

## 11. Amendment 2 (dated 2026-11-29, evening)

**Timing.** Written before any model was fitted on Round 3 news and before the prices for the new universe were
downloaded. The only data inspected was the shape of the shared news files: number of rows per year and ticker,
and how many tickers each article is tagged with. No returns, targets or predictions were looked at.

**Why.** The free Alpaca account returned no news before April 2026 (a 2023 test window returned zero
articles), so the planned download is not possible. A teammate shared the Benzinga headline files he downloaded
earlier: 100 tickers, about 420,000 rows (one per ticker per article), exact UTC times, January 2016 to
December 2025, with the list of tickers tagged on each article.

**Changes (these replace the corresponding items in Amendment 1 and section 2).**

1. **News source.** The shared Benzinga files, converted by `scripts/convert_sentimove_news.py`. Rows before
   2016-01-01 (a handful of stray rows) are dropped, and duplicate (ticker, article id) rows are removed.
   The company-specific filter (at most 5 tickers per article) from Amendment 1 stays.
2. **Universe.** The 100 tickers in the shared files, with no selection rule and no replacement. The candidate
   list and the selection rule in section 2 are not used. All are large, heavily traded US companies.
3. **Liquidity groups (test G4).** Terciles of median daily dollar volume over each ticker's first two years of
   price history, computed before any validation or holdout period. The lowest third is the "small liquidity
   group". It means the least liquid of these large companies, not small companies in general.
4. **Window.** News and prices from January 2016 to December 2025. Prices start in 2015 so that features have
   history. The holdout remains the last 20% of dates, so it covers roughly the last two years.
5. **Earnings dates.** yfinance, up to 60 past announcements per ticker. Coverage for early years may be
   incomplete, and the pre-registered requirement of at least 80% of expected quarters is no longer applied
   (there is no selection step). Earnings coverage per ticker will be reported.

**Unchanged.** Targets (session 1, session 5, gap), models, features, validation settings, the family of 18 tests,
the primary test (G1 on the gap), the decision rule and the single holdout run.

**Independence, stated plainly.** The same 100 stocks and a similar period (a 2024 to 2025 holdout) were used by
the teammate's SentiMove project, and we have seen his summary results. This round is therefore not an
independent test of his findings. What it adds is a different design: a price-only baseline that already
contains the earnings calendar, probability forecasts of large moves scored by the Brier score, a block
bootstrap with Holm correction over 18 tests, and a holdout that is run once. If the result agrees with his, it
supports it under a stricter test. If it does not, we report that.

**Further limitations.** Large, heavily covered companies only, so the answer may not carry over to small
companies. Headline only. The 2016 to 2019 news is thinner than later years (about 26,000 rows a year against about
58,000 from 2022). The news file was shared by a teammate and was not collected or checked by us.
