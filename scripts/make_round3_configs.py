"""Write the frozen round 3 configurations from the selected universe and the news window.

    python scripts/make_round3_configs.py --universe configs/round3_universe.csv \
        --news data/raw/round3/news/news_timed.csv

Everything except the ticker list and the study window comes from docs/preregistration_round3.md. The window
is the span of the news export (a property of the data, not of any result). Run once, then commit the two files
before any model is run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from newsgate.data.sources import TimedNewsSource


def build_config(tickers: list[str], start: str, end: str, horizon: int, args: argparse.Namespace) -> dict:
    return {
        "data": {
            "source": "timed", "news_path": args.news, "price_dir": f"{args.data_dir}/prices",
            "metadata_path": args.universe, "earnings_path": f"{args.data_dir}/earnings.csv",
            "tickers": tickers, "start": start, "end": end, "market_symbol": "SPY", "source_timezone": args.timezone,
            "timestamp_mode": "datetime", "cache_dir": "data/processed/round3",
        },
        "sentiment": {"scorers": ["vader", "lm", "finbert"],
                      "lm_dictionary_path": "data/external/Loughran-McDonald_MasterDictionary_1993-2025.csv"},
        "features": {"use_tags": True},
        "target": {"horizon": horizon, "quantile": 0.9, "threshold_scope": "ticker", "origin": "open"},
        "evaluation": {
            "min_train_days": 252, "test_block_days": 63, "purge_days": 5 if horizon == 1 else 10,
            "holdout_fraction": 0.2, "bootstrap_resamples": 2000, "block_length": 10 if horizon == 1 else 20,
            "alpha": 0.05, "seed": 0, "kinds": ["logistic"], "feature_sets": ["price_only", "price_news", "price_tags"],
        },
        "gate": {"enabled": True, "kind": "logistic", "regressor": "lightgbm"},
        "run": {"name": f"round3_h{horizon}", "output_dir": "outputs"},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="configs/round3_universe.csv")
    ap.add_argument("--data-dir", default="data/raw/round3")
    ap.add_argument("--news", default="data/raw/round3/news/news_timed.csv")
    ap.add_argument("--timezone", default="UTC")
    ap.add_argument("--out-dir", default="configs")
    args = ap.parse_args()

    tickers = sorted(pd.read_csv(args.universe)["ticker"])
    news = TimedNewsSource(args.news, tickers, source_tz=args.timezone).load()
    start, end = str(news["published_at"].min().date()), str(news["published_at"].max().date())
    for horizon in (1, 5):
        path = Path(args.out_dir) / f"round3_h{horizon}.yaml"
        header = (f"# Round 3, horizon {horizon}. FROZEN by docs/preregistration_round3.md once committed.\n"
                  f"# Universe: {len(tickers)} tickers selected by scripts/select_round3_universe.py. Window {start} to {end}.\n")
        path.write_text(header + yaml.safe_dump(build_config(tickers, start, end, horizon, args), sort_keys=False))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
