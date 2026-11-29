"""The whole round 3 chain on synthetic data, using the same file formats as the real data."""

import pandas as pd
import pytest

from newsgate.config import config_from_dict
from newsgate.evaluation import family3
from newsgate import pipeline


@pytest.fixture(scope="module")
def round3_run(world, tmp_path_factory):
    root = tmp_path_factory.mktemp("round3")
    (root / "prices").mkdir()
    for ticker, g in world.prices.groupby("ticker"):
        g.drop(columns="ticker").to_csv(root / "prices" / f"{ticker}.csv", index=False)
    news = world.news.assign(timezone="UTC", n_symbols=1)[["ticker", "published_at", "timezone", "headline", "n_symbols"]].rename(columns={"published_at": "datetime"})
    news.to_csv(root / "news.csv", index=False)
    rows = []
    for ticker, g in world.prices.groupby("ticker"):
        for d in g["date"].iloc[80::63]:
            rows.append({"ticker": ticker, "announced_at_utc": str(d + pd.Timedelta(hours=12)), "session": "bmo"})
    pd.DataFrame(rows).to_csv(root / "earnings.csv", index=False)
    tickers = list(world.tickers)
    pd.DataFrame({"ticker": tickers, "size_group": ["small", "small"] + ["mid"] * (len(tickers) - 2)}).to_csv(root / "universe.csv", index=False)

    def make(horizon, kind="session"):
        return config_from_dict({
            "data": {"source": "timed", "news_path": str(root / "news.csv"), "price_dir": str(root / "prices"),
                     "metadata_path": str(root / "universe.csv"), "earnings_path": str(root / "earnings.csv"),
                     "tickers": tickers, "cache_dir": str(root / "cache"), "market_symbol": "SPY"},
            "sentiment": {"scorers": ["vader"]},
            "features": {"use_tags": True},
            "target": {"horizon": horizon, "origin": "open", "kind": kind},
            "evaluation": {"min_train_days": 250, "test_block_days": 80, "purge_days": 5 if horizon == 1 else 10,
                           "bootstrap_resamples": 200, "block_length": 10, "kinds": ["logistic"],
                           "feature_sets": ["price_only", "price_news", "price_tags"]},
            "gate": {"kind": "logistic", "min_history_folds": 1, "regressor": "ridge"},
            "run": {"name": f"r3_{kind}{horizon}", "output_dir": str(root / "out")},
        })

    cfgs = [make(1), make(5), make(1, "gap")]
    for cfg in cfgs:
        pipeline.run_panel(cfg)
        pipeline.run_cv(cfg)
        pipeline.run_holdout(cfg)
    return cfgs


def test_panel_has_calendar_tags_size_group_and_open_targets(round3_run):
    panel = pd.read_parquet(f"{round3_run[0].run.output_dir}/{round3_run[0].run.name}/panel.parquet")
    assert {"cal_reaction_today", "tag_earnings", "size_group", "att_surprise"} <= set(panel.columns)
    assert set(panel["size_group"].dropna()) == {"small", "mid"}
    assert panel["cal_reaction_today"].sum() > 0


def test_round3_family_runs_on_cv_and_holdout(round3_run):
    for split in ("cv", "holdout"):
        table = family3.run_family(round3_run, split)
        assert len(table) == 18 and table["primary"].sum() == 1
        assert table["n_rows"].min() > 0
        assert set(table["test"]) == {"G1", "G2", "G3", "G4", "G5", "G6"}


def test_the_holdout_comes_after_cross_validation_in_time(round3_run):
    root = f"{round3_run[0].run.output_dir}/{round3_run[0].run.name}"
    cv, hold = pd.read_parquet(f"{root}/oof_cv.parquet"), pd.read_parquet(f"{root}/oof_holdout.parquet")
    assert cv["date"].max() < hold["date"].min()


def test_config_generator_writes_loadable_frozen_configs(tmp_path, world):
    import importlib.util
    import sys

    from newsgate.config import load_config

    news = world.news.assign(timezone="UTC", n_symbols=1)[["ticker", "published_at", "timezone", "headline", "n_symbols"]].rename(columns={"published_at": "datetime"})
    news.to_csv(tmp_path / "news.csv", index=False)
    pd.DataFrame({"ticker": list(world.tickers), "size_group": "mid"}).to_csv(tmp_path / "universe.csv", index=False)
    spec = importlib.util.spec_from_file_location("make_round3_configs", "scripts/make_round3_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = ["x", "--universe", str(tmp_path / "universe.csv"), "--news", str(tmp_path / "news.csv"), "--out-dir", str(tmp_path)]
    old, sys.argv = sys.argv, argv
    try:
        assert module.main() == 0
    finally:
        sys.argv = old
    h1, h5 = load_config(tmp_path / "round3_h1.yaml"), load_config(tmp_path / "round3_h5.yaml")
    gap = load_config(tmp_path / "round3_gap1.yaml")
    assert (gap.target.kind, gap.target.horizon, gap.target.origin) == ("gap", 1, "open")
    assert h1.data.max_symbols_per_article == 5 and gap.evaluation.purge_days == 5
    assert (h1.target.horizon, h5.target.horizon) == (1, 5)
    assert h1.target.origin == h5.target.origin == "open"
    assert (h1.evaluation.purge_days, h5.evaluation.purge_days) == (5, 10)
    assert (h1.evaluation.block_length, h5.evaluation.block_length) == (10, 20)
    assert h1.evaluation.min_train_days == 252 and h1.evaluation.bootstrap_resamples == 2000
    assert h1.sentiment.scorers == ["vader", "lm", "finbert"] and h1.features.use_tags
    assert sorted(h1.data.tickers) == sorted(world.tickers) and h1.data.start and h1.data.end
