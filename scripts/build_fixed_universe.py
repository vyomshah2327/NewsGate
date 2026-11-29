"""Write configs/round3_universe.csv for a fixed ticker list (Amendment 2): no selection, only liquidity groups.

    python scripts/build_fixed_universe.py --tickers configs/round3_tickers.txt --prices data/raw/round3/prices

Liquidity groups are terciles of median daily dollar volume (close x volume) over the first two years of each
ticker's price history, which is before any validation or holdout period. The lowest third is "small".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build(tickers: list[str], price_dir: Path, years: int = 2) -> pd.DataFrame:
    rows = []
    for t in tickers:
        p = price_dir / f"{t}.csv"
        if not p.exists():
            raise SystemExit(f"No price file for {t} in {price_dir}; run scripts/fetch_round3_data.py first")
        px = pd.read_csv(p, parse_dates=["Date"]).sort_values("Date")
        head = px[px["Date"] < px["Date"].min() + pd.DateOffset(years=years)]
        rows.append({"ticker": t, "median_dollar_volume": float((head["Close"] * head["Volume"]).median())})
    table = pd.DataFrame(rows)
    rank = table["median_dollar_volume"].rank(method="first")
    n = len(table)
    table["size_group"] = pd.cut(rank, [0, n / 3, 2 * n / 3, n + 1], labels=["small", "mid", "large"]).astype(str)
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", default="configs/round3_tickers.txt")
    ap.add_argument("--prices", default="data/raw/round3/prices")
    ap.add_argument("--out", default="configs/round3_universe.csv")
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in Path(args.tickers).read_text().split() if t.strip()]
    table = build(tickers, Path(args.prices))
    table.to_csv(args.out, index=False)
    print(table["size_group"].value_counts().to_string())
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
