"""Round 4 report: the three pre-registered confirmation tests with Holm correction over the three.

    python scripts/report_round4.py --config configs/round4_confirm.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from newsgate.config import load_config
from newsgate.evaluation import family3
from newsgate.evaluation.comparisons import compare_models
from newsgate.evaluation.multitest import holm_adjust

TEST_IDS = ("G1", "G2", "G3")


def report(cfg) -> pd.DataFrame:
    frame = family3._load_frame(cfg, "holdout")
    rows = []
    for test_id, label, challenger, subset, mask in family3.TESTS:
        if test_id not in TEST_IDS:
            continue
        res = compare_models(frame[mask(frame)], [(label, challenger, family3.PRICE_ONLY)], cfg.evaluation).iloc[0].to_dict()
        res.update({"test": test_id, "subset": subset, "primary": test_id == "G1"})
        rows.append(res)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_adjust(table["p_value"].to_numpy())
    table["significant"] = (table["p_holm"] < cfg.evaluation.alpha) & (table["mean_diff"] < 0) & (table["ci_high"] < 0)
    return table[["test", "subset", "primary", "n_rows", "n_dates", "baseline_brier", "mean_diff", "relative_change_pct",
                  "ci_low", "ci_high", "p_value", "p_holm", "significant"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/round4_confirm.yaml")
    ap.add_argument("--out", default="results/round4_confirmation.csv")
    args = ap.parse_args()
    table = report(load_config(args.config))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
