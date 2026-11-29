"""The pre-registered family of tests for round 3 (see docs/preregistration_round3.md).

For each horizon there are six comparisons against the logistic price-only model, whose features
already include the scheduled earnings calendar:

* G1 price + all news (all rows), G2 the same on earnings reaction days, G3 on high-attention days,
  G4 on the small liquidity group, G5 price + event-type tags (all rows), G6 the gate.

With two horizons that is twelve tests, and Holm correction is applied across all twelve together. The
single primary test is G2 at the shortest horizon. Nothing is fit or tuned here: every test only compares
out-of-fold predictions that already exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

from newsgate.config import Config, EvalConfig
from newsgate.evaluation.comparisons import compare_models
from newsgate.evaluation.multitest import holm_adjust
from newsgate.evaluation.runner import column_for

KIND = "logistic"
HIGH_ATTENTION_SURPRISE = 1.0
PRICE_ONLY = column_for(f"{KIND}:price_only")
NEWS = column_for(f"{KIND}:price_news")
TAGS = column_for(f"{KIND}:price_tags")
SUBSET_COLUMNS = ("att_has_news", "att_surprise", "cal_reaction_today", "size_group")


def all_rows(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=frame.index)


def earnings_days(frame: pd.DataFrame) -> pd.Series:
    return frame["cal_reaction_today"] > 0


def high_attention(frame: pd.DataFrame) -> pd.Series:
    return (frame["att_has_news"] > 0) & (frame["att_surprise"] >= HIGH_ATTENTION_SURPRISE)


def small_group(frame: pd.DataFrame) -> pd.Series:
    return frame["size_group"].astype(str) == "small"


# (id, label, challenger column, subset label, subset mask)
TESTS: list[tuple[str, str, str, str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("G1", "price + all news", NEWS, "all rows", all_rows),
    ("G2", "price + all news", NEWS, "earnings reaction days", earnings_days),
    ("G3", "price + all news", NEWS, "high-attention days", high_attention),
    ("G4", "price + all news", NEWS, "small liquidity group", small_group),
    ("G5", "price + event tags", TAGS, "all rows", all_rows),
    ("G6", "gate", "p__gate", "gate rows", all_rows),
]
PRIMARY_TEST = "G2"


def compute_family(frames: Mapping[int, pd.DataFrame], eval_cfgs: Mapping[int, EvalConfig]) -> pd.DataFrame:
    """Run all tests. ``frames`` maps horizon to out-of-fold rows that also carry the subset columns."""
    primary_horizon = min(frames)
    rows = []
    for horizon in sorted(frames):
        frame = frames[horizon]
        for test_id, label, challenger, subset, mask in TESTS:
            part = frame[mask(frame)]
            result = compare_models(part, [(label, challenger, PRICE_ONLY)], eval_cfgs[horizon])
            if result.empty:
                raise ValueError(f"{test_id} at horizon {horizon} has no rows; check the prediction columns and subsets")
            row = result.iloc[0].to_dict()
            row.update({"test": test_id, "horizon": horizon, "subset": subset,
                        "primary": test_id == PRIMARY_TEST and horizon == primary_horizon})
            rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm_family"] = holm_adjust(table["p_value"].to_numpy())
    table["family_size"] = len(table)
    alpha = eval_cfgs[primary_horizon].alpha
    table["significant_family"] = (table["p_holm_family"] < alpha) & (table["mean_diff"] < 0) & (table["ci_high"] < 0)
    cols = ["test", "horizon", "comparison", "subset", "primary", "n_rows", "n_dates", "baseline_brier", "mean_diff",
            "relative_change_pct", "ci_low", "ci_high", "p_value", "p_holm_family", "significant_family", "family_size"]
    return table[cols]


def _load_frame(cfg: Config, split: str) -> pd.DataFrame:
    root = Path(cfg.run.output_dir) / cfg.run.name
    oof = pd.read_parquet(root / ("oof_cv.parquet" if split == "cv" else "oof_holdout.parquet"))
    wanted = [c for c in SUBSET_COLUMNS if c not in oof.columns]
    if wanted:
        import pyarrow.parquet as pq

        panel_cols = pq.read_schema(root / "panel.parquet").names
        present = [c for c in wanted if c in panel_cols]
        missing = [c for c in wanted if c not in panel_cols]
        if missing:
            raise KeyError(f"The panel lacks {missing}; round 3 needs the earnings calendar and a size_group column")
        panel = pd.read_parquet(root / "panel.parquet", columns=["ticker", "date"] + present)
        oof = oof.merge(panel, on=["ticker", "date"], how="left")
    return oof


def run_family(cfgs: list[Config], split: str = "cv", out_dir: str | Path | None = None) -> pd.DataFrame:
    by_horizon = {c.target.horizon: c for c in cfgs}
    if len(by_horizon) != len(cfgs):
        raise ValueError("Each configuration must use a different horizon")
    table = compute_family({h: _load_frame(c, split) for h, c in by_horizon.items()},
                           {h: c.evaluation for h, c in by_horizon.items()})
    target = Path(out_dir) if out_dir else Path(cfgs[0].run.output_dir) / "family"
    target.mkdir(parents=True, exist_ok=True)
    table.to_csv(target / f"family3_{split}.csv", index=False)
    return table
