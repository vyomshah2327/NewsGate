"""Round 4 (confirmation on fresh 2026 news): combine the news files and write the frozen configuration.

    python scripts/make_round4_config.py --alpaca data/raw/round4/alpaca_2026/news_timed.csv

Training news: the Round 3 Benzinga file up to 2025-12-31. Test news: the Alpaca download from --test-start on.
Rows dated between 2026-01-01 and the day before --test-start are dropped from the panel (no news coverage there),
so that days with no coverage are not read as days without news. Writes data/raw/round4/news/news_timed.csv and
configs/round4_confirm.yaml. See docs/preregistration_round4.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def combine(benzinga: pd.DataFrame, alpaca: pd.DataFrame, tickers: list[str], test_start: str) -> pd.DataFrame:
    cols = ["ticker", "datetime", "timezone", "headline", "source", "url", "n_symbols"]
    old = benzinga[pd.to_datetime(benzinga["datetime"]) < pd.Timestamp("2026-01-01")]
    new = alpaca[pd.to_datetime(alpaca["datetime"]) >= pd.Timestamp(test_start)]
    new = new[new["ticker"].isin(tickers)]
    if new.empty:
        raise SystemExit("The Alpaca file has no news for these tickers on or after the test start")
    return pd.concat([old[cols], new.reindex(columns=cols).assign(timezone="UTC")], ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpaca", required=True)
    ap.add_argument("--benzinga", default="data/raw/round3/news/news_timed.csv")
    ap.add_argument("--base-config", default="configs/round3_gap1.yaml")
    ap.add_argument("--test-start", default="2026-05-01")
    ap.add_argument("--out-news", default="data/raw/round4/news/news_timed.csv")
    ap.add_argument("--out-config", default="configs/round4_confirm.yaml")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.base_config))
    tickers = base["data"]["tickers"]
    news = combine(pd.read_csv(args.benzinga), pd.read_csv(args.alpaca), tickers, args.test_start)
    Path(args.out_news).parent.mkdir(parents=True, exist_ok=True)
    news.to_csv(args.out_news, index=False)
    last = str(pd.to_datetime(news["datetime"]).max().date())

    cfg = base
    cfg["data"].update({"news_path": args.out_news, "end": last, "skip_from": "2026-01-01",
                        "skip_to": str((pd.Timestamp(args.test_start) - pd.Timedelta(days=1)).date())})
    cfg["target"]["kind"] = "gap_excess"
    cfg["evaluation"].update({"holdout_start": args.test_start, "feature_sets": ["price_only", "price_news"]})
    cfg["gate"]["enabled"] = False
    cfg["run"]["name"] = "round4_confirm"
    header = ("# Round 4, confirmation on fresh 2026 news. FROZEN by docs/preregistration_round4.md once committed.\n"
              "# Run the holdout exactly once.\n")
    Path(args.out_config).write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {args.out_news}: {len(news)} rows, last news {last}; wrote {args.out_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
