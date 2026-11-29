# Round 3 data guide: what to download and how

Round 3 needs three things for the candidate tickers in `configs/round3_candidates.csv`.
The folder layout below is what the code expects.

```
data/raw/round3/
    news/news_timed.csv         <- you get this from the library (section 1)
    prices/<TICKER>.csv         <- produced by scripts/fetch_round3_data.py (section 2)
    earnings.csv                <- produced by the same script
    instruments.csv             <- produced by the same script
    MANIFEST.txt                <- produced by the same script
```

## 1. Timed news (the important part)

**What we need.** One row per headline per company, with the exact time of publication.

| column | required | example |
|---|---|---|
| `ticker` | yes | `AAPL` |
| `datetime` | yes | `2024-05-02 20:31:07` |
| `timezone` | yes unless the datetime already has an offset | `UTC` or `America/New_York` |
| `headline` | yes | `Apple posts record services revenue` |
| `source` | optional | `Reuters` |
| `url` | optional | |

Plain CSV, one header row, UTF-8. Excel files (`.xlsx`) also work. If the export has a different
column name (`Date`, `Time`, `Title`, `Story Headline` and so on) the loader recognises the usual
spellings, and you can rename the columns yourself if it does not.

**How far back.** Ask for **2022-01-01 up to the last full trading day**. If the source only allows
less, take as much as it allows. The absolute minimum is 2024-01-01, and everything from the earliest
date you can get through today is used, because more history means more training data.
Record the exact date you downloaded it.

**Which companies.** All 180 tickers in the candidate list. If that is too many for one session,
start with the first 60 of each liquidity group (the file is already ranked within each group, so
sort by `size_tercile` and `rank_in_tercile`) and do the rest later. We pick the final 100 from
whatever comes back, by the rule in the pre-registration, so a partial export is fine.

**Which news.** Company-tagged headlines are enough. Do not filter by topic or sentiment, and do not
remove anything because it looks unimportant: the study applies its own rules and we do not want a
hand-picked sample.

**Where to look (ask the library, I cannot check which of these Western has).** Any of these can work,
and the question to ask the data librarian is: *"I need timestamped company news headlines for about
180 US tickers from 2022 to now, exported to a file. Which terminal or database should I use?"*

1. WRDS, if Western has it: the RavenPack news analytics datasets carry timestamps to the millisecond
   and a ticker for every story. This is the best fit if it is available.
2. LSEG Workspace or Eikon (Refinitiv): news headlines by company with times. Some versions limit how
   far back a search can go, so check that first.
3. Bloomberg terminal: news search by ticker with times. Exporting many headlines in bulk can be
   awkward, so check with the librarian whether an automated export is allowed.

If bulk export is not possible from any of these, tell me what *is* possible (for example "only the
last 12 months" or "only 50 tickers") and I will adapt the plan. Do not scrape the terminal screens by
hand and do not break a licence agreement: ask the library what is permitted for research.

## 1a. Recommended: Alpaca (Benzinga news, exact times, about 2016 onwards)

1. Create a free account at alpaca.markets and generate an API key and secret in the dashboard.
   Never paste them into chat, files or git. Use environment variables only.
2. In the terminal: `export ALPACA_KEY=...` and `export ALPACA_SECRET=...`
3. Trial: `python scripts/fetch_round3_news.py --provider alpaca --start 2022-01-01 --limit-tickers 3`
4. Full run (resumable, safe to stop and restart): same command without `--limit-tickers`.
5. The file has an `n_symbols` column; Round 3 drops articles with more than 5 tickers.

## 1b. Timed news from a web API (instead of the library)

`scripts/fetch_round3_news.py` downloads headlines with exact UTC times from Finnhub, Alpha Vantage or
Polygon and writes `data/raw/round3/news/news_timed.csv` in the format above. Put your key in an
environment variable, never in a file, and never in a chat:

```bash
export NEWS_API_KEY=your_key_here
python scripts/fetch_round3_news.py --provider finnhub --start 2025-11-30 --end 2026-11-27 --limit-tickers 5   # trial
python scripts/fetch_round3_news.py --provider finnhub --start 2025-11-30 --end 2026-11-27                       # full run
```

Plan limits change, so check each provider's current terms. As of writing: the free Finnhub plan reaches back
about one year (enough for a pilot, probably too short for a full test); Alpha Vantage and Polygon need a paid
plan for several years of history. A full multi-year download is a few thousand calls per provider. The script
resumes if it stops. The data is licensed for your own research use, so it stays out of the repository.

## 2. Prices, earnings dates and instrument types (one command on your Mac)

```bash
cd "<project folder>"
source <your venv>/bin/activate
pip install yfinance
python scripts/fetch_round3_data.py --candidates configs/round3_candidates.csv \
    --start 2021-10-01 --out data/raw/round3
```

It takes a few minutes. It writes prices for all candidates plus SPY, a list of earnings
announcements with a before-open or after-close flag, the instrument type of each ticker (so funds
can be excluded by rule), and a manifest with checksums. If some tickers fail, `fetch_log.csv` says
which. Failures are fine: the selection rule simply replaces a ticker that has no data.

## 3. Tell me when it is in the folder

Put the news file in `data/raw/round3/news/news_timed.csv`. With the folder connected, I take it from
there. Before any model is run I will only report counts (rows, tickers, date ranges, missing
timestamps), never any relation between news and returns.
