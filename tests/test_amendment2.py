"""Amendment 2: shared Benzinga files, fixed ticker universe."""

import importlib.util

import pandas as pd
import pytest


def _load(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_converter_keeps_own_ticker_counts_symbols_and_drops_old_rows(tmp_path):
    conv = _load("convert_sentimove_news")
    d = tmp_path / "news"
    d.mkdir()
    base = {"headline": ["a", "a", "old", " "], "source": "benzinga", "url": "u",
            "created_at": pd.to_datetime(["2020-01-02 14:00", "2020-01-02 14:00", "2013-01-02 14:00", "2020-01-03 14:00"], utc=True),
            "id": [1, 1, 2, 3], "symbols": [["AAPL", "MSFT"], ["AAPL", "MSFT"], ["AAPL"], ["AAPL"]]}
    pd.DataFrame(base).to_parquet(d / "AAPL.parquet")
    out = conv.convert(d, "2016-01-01")
    assert len(out) == 1 and out.iloc[0]["ticker"] == "AAPL" and out.iloc[0]["n_symbols"] == 2
    assert out.iloc[0]["datetime"] == "2020-01-02 14:00:00" and out.iloc[0]["timezone"] == "UTC"


def test_fixed_universe_splits_into_liquidity_terciles(tmp_path):
    build = _load("build_fixed_universe")
    dates = pd.bdate_range("2016-01-04", periods=600)
    tickers = [f"T{i}" for i in range(9)]
    for i, t in enumerate(tickers):
        pd.DataFrame({"Date": dates, "Close": 10.0, "Volume": 1000.0 * (i + 1)}).to_csv(tmp_path / f"{t}.csv", index=False)
    out = build.build(tickers, tmp_path).set_index("ticker")
    assert out["size_group"].value_counts().to_dict() == {"small": 3, "mid": 3, "large": 3}
    assert out.loc["T0", "size_group"] == "small" and out.loc["T8", "size_group"] == "large"
    with pytest.raises(SystemExit):
        build.build(["MISSING"], tmp_path)


def test_round4_combines_old_benzinga_with_new_alpaca_only_after_the_test_start():
    mod = _load("make_round4_config")
    cols = ["ticker", "datetime", "timezone", "headline", "source", "url", "n_symbols"]
    old = pd.DataFrame([["AAA", "2025-12-30 15:00:00", "UTC", "old", "b", "u", 1], ["AAA", "2026-02-01 15:00:00", "UTC", "stray", "b", "u", 1]], columns=cols)
    new = pd.DataFrame([["AAA", "2026-04-29 15:00:00", "UTC", "too early", "f", "u", 1], ["AAA", "2026-05-02 15:00:00", "UTC", "new", "f", "u", 1],
                        ["ZZZ", "2026-05-02 15:00:00", "UTC", "other ticker", "f", "u", 1]], columns=cols)
    out = mod.combine(old, new, ["AAA"], "2026-05-01")
    assert sorted(out["headline"]) == ["new", "old"]
    with pytest.raises(SystemExit):
        mod.combine(old, new.iloc[:1], ["AAA"], "2026-05-01")
