import numpy as np
import pandas as pd
import pytest

from newsgate.data.universe import UniverseRule, build_facts, select_universe
from newsgate.evaluation import family3

START, END = pd.Timestamp("2024-01-02"), pd.Timestamp("2025-12-31")


def _candidates():
    rows = []
    for group in ("small", "mid", "large"):
        for rank in range(1, 61):
            rows.append({"ticker": f"{group[0].upper()}{rank}", "size_tercile": group, "rank_in_tercile": rank})
    return pd.DataFrame(rows)


def _facts(candidates):
    return pd.DataFrame({"ticker": candidates["ticker"], "quote_type": "EQUITY", "price_share": 1.0, "first_gap_days": 0,
                         "last_gap_days": 0, "n_timed_articles": 500, "n_earnings": 8})


def test_selection_takes_the_first_candidates_in_rank_order_when_all_qualify():
    cands = _candidates()
    out = select_universe(cands, _facts(cands), START, END)
    assert len(out) == 100 and out["size_group"].value_counts().to_dict() == {"small": 34, "mid": 33, "large": 33}
    assert set(out[out["size_group"] == "small"]["rank_in_tercile"]) == set(range(1, 35))


def test_failing_candidates_are_replaced_by_the_next_in_rank_and_reasons_are_recorded():
    cands = _candidates()
    facts = _facts(cands)
    facts.loc[facts["ticker"] == "S2", "quote_type"] = "ETF"
    facts.loc[facts["ticker"] == "S3", "n_timed_articles"] = 10
    facts.loc[facts["ticker"] == "S4", "price_share"] = 0.5
    facts.loc[facts["ticker"] == "S5", "n_earnings"] = 1
    out = select_universe(cands, facts, START, END)
    small = set(out[out["size_group"] == "small"]["ticker"])
    assert not {"S2", "S3", "S4", "S5"} & small
    assert {"S35", "S36", "S37", "S38"} <= small  # the next four in rank order step in
    audit = out.attrs["audit"].set_index("ticker")
    assert "instrument type ETF" in audit.loc["S2", "rejected_because"]
    assert "too few timed articles" in audit.loc["S3", "rejected_because"]
    assert "incomplete price history" in audit.loc["S4", "rejected_because"]
    assert "too few earnings dates" in audit.loc["S5", "rejected_because"]


def test_fewer_qualifying_candidates_than_the_quota_gives_a_smaller_universe():
    cands = _candidates()
    facts = _facts(cands)
    facts.loc[facts["ticker"].str.startswith("L") & (facts["ticker"] != "L1"), "quote_type"] = "ETF"
    out = select_universe(cands, facts, START, END)
    assert out["size_group"].value_counts().to_dict()["large"] == 1


def test_build_facts_measures_coverage_and_counts():
    cands = pd.DataFrame({"ticker": ["AAA", "BBB"]})
    days = pd.bdate_range(START, END)
    prices = {"AAA": pd.DataFrame({"date": days}), "BBB": pd.DataFrame({"date": days[100:]})}
    facts = build_facts(cands, prices, pd.Series({"AAA": 300}), pd.Series({"AAA": 8}),
                        pd.DataFrame({"ticker": ["AAA"], "quote_type": ["EQUITY"]}), days, START, END).set_index("ticker")
    assert facts.loc["AAA", "price_share"] == 1.0 and facts.loc["AAA", "n_timed_articles"] == 300
    assert facts.loc["BBB", "price_share"] < 0.9 and facts.loc["BBB", "first_gap_days"] > 100
    assert facts.loc["BBB", "n_timed_articles"] == 0


# ------------------------------------------------------------------ the round 3 family
def _frames(n_dates=200, n_tickers=12, effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_dates)
    idx = pd.MultiIndex.from_product([[f"T{i}" for i in range(n_tickers)], dates], names=["ticker", "date"]).to_frame(index=False)
    p = rng.uniform(0.05, 0.2, len(idx))
    y = (rng.random(len(idx)) < p).astype(int)
    idx["y"] = y
    idx[family3.PRICE_ONLY] = p
    for col in (family3.NEWS, family3.TAGS, "p__gate"):
        idx[col] = np.clip(p + effect * (y - p), 1e-3, 1 - 1e-3)
    idx["att_has_news"] = rng.integers(0, 2, len(idx))
    idx["att_surprise"] = rng.normal(0.5, 1.0, len(idx))
    idx["cal_reaction_today"] = (rng.random(len(idx)) < 0.05).astype(float)
    idx["size_group"] = np.where(idx["ticker"].isin([f"T{i}" for i in range(4)]), "small", "mid")
    return idx


def _eval_cfg():
    import dataclasses

    from tests.conftest import small_config

    return dataclasses.replace(small_config().evaluation, bootstrap_resamples=2000)  # the registered number


KEYS = [("session", 1), ("session", 5), ("gap", 1)]


def test_family3_has_eighteen_tests_and_the_primary_is_all_rows_on_the_gap_target():
    cfgs = {k: _eval_cfg() for k in KEYS}
    table = family3.compute_family({k: _frames(seed=i) for i, k in enumerate(KEYS)}, cfgs)
    assert len(table) == 18 and (table["family_size"] == 18).all()
    primary = table[table["primary"]]
    assert len(primary) == 1 and primary.iloc[0]["test"] == "G1" and primary.iloc[0]["target"] == "gap"
    assert set(table["target"]) == {"session", "gap"}
    assert set(table["subset"]) == {"all rows", "earnings reaction days", "high-attention days", "small liquidity group", "gate rows"}
    assert (table["p_holm_family"] >= table["p_value"] - 1e-12).all()
    assert not table["significant_family"].any()  # no effect in the data, so nothing may be significant


def test_family3_flags_a_real_improvement():
    cfgs = {k: _eval_cfg() for k in KEYS}
    table = family3.compute_family({k: _frames(effect=0.6, seed=i) for i, k in enumerate(KEYS)}, cfgs)
    all_rows = table[table["subset"] == "all rows"]
    assert (all_rows["mean_diff"] < 0).all() and all_rows["significant_family"].all()


def test_subset_masks_select_the_right_rows():
    f = _frames()
    assert family3.earnings_days(f).sum() == (f["cal_reaction_today"] > 0).sum()
    assert set(f[family3.small_group(f)]["size_group"]) == {"small"}
    assert family3.high_attention(f).sum() == ((f["att_has_news"] > 0) & (f["att_surprise"] >= 1.0)).sum()
