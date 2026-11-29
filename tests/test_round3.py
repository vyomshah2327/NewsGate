"""Round 3 building blocks: open-based timing, open-to-close targets, earnings calendar, tags, timed news."""

import numpy as np
import pandas as pd
import pytest

from newsgate.config import config_from_dict
from newsgate.data.alignment import OPEN_MINUTES, assign_feature_dates
from newsgate.data.calendar import TradingCalendar
from newsgate.data.earnings import load_earnings, reaction_days
from newsgate.data.sources import TimedNewsSource
from newsgate.events.tags import TAG_NAMES, tag_headlines
from newsgate.features.base import FeatureContext
from newsgate.features.calendar_feats import EarningsCalendarFeatures
from newsgate.features.panel import build_panel
from newsgate.labels import add_targets
from tests.conftest import small_config

DAYS = pd.bdate_range("2024-03-04", periods=12)  # Mon 4 Mar 2024 onward, no holidays in this stretch


def _calendar() -> TradingCalendar:
    return TradingCalendar(DAYS)


def _news(times_utc: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"published_at": pd.to_datetime(times_utc), "has_time": True})


# ---------------------------------------------------------------- alignment before the open
def test_open_cutoff_uses_premarket_news_the_same_day_and_later_news_the_next_day():
    # 12 Mar 2024 is in US daylight time: 08:00 ET = 12:00 UTC, 10:00 ET = 14:00 UTC, 17:00 ET = 21:00 UTC.
    news = _news(["2024-03-12 12:00", "2024-03-12 14:00", "2024-03-12 21:00"])
    out = assign_feature_dates(news, _calendar(), OPEN_MINUTES)
    assert list(out["feature_date"]) == [pd.Timestamp("2024-03-12"), pd.Timestamp("2024-03-13"), pd.Timestamp("2024-03-13")]


def test_open_cutoff_sends_weekend_news_to_monday_and_the_close_rule_is_unchanged():
    saturday = _news(["2024-03-09 15:00"])  # Saturday 11:00 ET
    assert assign_feature_dates(saturday, _calendar(), OPEN_MINUTES)["feature_date"].iloc[0] == pd.Timestamp("2024-03-11")
    midday = _news(["2024-03-12 14:00"])  # 10:00 ET: before the 16:00 close but after the open
    assert assign_feature_dates(midday, _calendar())["feature_date"].iloc[0] == pd.Timestamp("2024-03-12")
    assert assign_feature_dates(midday, _calendar(), OPEN_MINUTES)["feature_date"].iloc[0] == pd.Timestamp("2024-03-13")


# ---------------------------------------------------------------- targets from the open
def _prices(n=8, adj_factor=0.5) -> pd.DataFrame:
    dates = DAYS[:n]
    close = np.linspace(100, 110, n)
    open_ = close * 0.98
    return pd.DataFrame({"ticker": "AAA", "date": dates, "open": open_, "high": close * 1.01, "low": open_ * 0.99,
                         "close": close, "adj_close": close * adj_factor, "volume": 1e6})


def test_open_targets_are_open_to_close_for_horizon_one_and_use_adjusted_prices():
    prices = _prices()
    out = add_targets(prices, pd.DataFrame({"date": prices["date"], "mkt_logret": 0.0}), 1, "open").reset_index()
    expected = np.log(prices["close"] / prices["open"]).to_numpy()  # the adjustment factor cancels
    assert np.allclose(out["tgt_fwd_ret"], expected)
    assert (out["tgt_end_date"] == out["date"]).all()
    assert out["tgt_abn"].isna().all()


def test_open_targets_for_horizon_three_end_two_sessions_later():
    prices = _prices()
    out = add_targets(prices, pd.DataFrame({"date": prices["date"], "mkt_logret": 0.0}), 3, "open").reset_index()
    first = out.iloc[0]
    assert first["tgt_end_date"] == prices["date"].iloc[2]
    assert first["tgt_fwd_ret"] == pytest.approx(np.log(prices["close"].iloc[2] / prices["open"].iloc[0]))
    assert out["tgt_fwd_ret"].iloc[-2:].isna().all()  # the last two rows have no complete window


# ---------------------------------------------------------------- earnings calendar
def _earnings(rows):
    return pd.DataFrame(rows, columns=["ticker", "announced_at", "session"]).assign(
        announced_at=lambda d: pd.to_datetime(d["announced_at"]))


def test_reaction_day_before_open_after_close_and_unknown():
    cal = _calendar()
    # Wed 6 Mar 2024: 12:30 UTC = 07:30 ET (before open); 21:30 UTC = 16:30 ET (after close); midnight = no time.
    earn = _earnings([("AAA", "2024-03-06 12:30", "auto"), ("BBB", "2024-03-06 21:30", "auto"), ("CCC", "2024-03-06 00:00", "unknown")])
    out = reaction_days(earn, cal)
    got = {(r.ticker, r.reaction_date) for r in out.itertuples()}
    assert ("AAA", pd.Timestamp("2024-03-06")) in got
    assert ("BBB", pd.Timestamp("2024-03-07")) in got and ("BBB", pd.Timestamp("2024-03-06")) not in got
    assert {("CCC", pd.Timestamp("2024-03-06")), ("CCC", pd.Timestamp("2024-03-07"))} <= got


def test_reaction_day_for_a_weekend_announcement_is_the_next_trading_day():
    earn = _earnings([("AAA", "2024-03-09 15:00", "auto")])  # Saturday
    out = reaction_days(earn, _calendar())
    assert out["reaction_date"].tolist() == [pd.Timestamp("2024-03-11")]


def test_load_earnings_reads_the_fetch_script_format(tmp_path):
    path = tmp_path / "earnings.csv"
    pd.DataFrame({"ticker": ["AAA"], "announced_at_utc": ["2024-03-06 12:30:00"], "session": ["bmo"]}).to_csv(path, index=False)
    out = load_earnings(path)
    assert out["session"].iloc[0] == "bmo" and out["announced_at"].iloc[0] == pd.Timestamp("2024-03-06 12:30")


def _cal_features(origin: str, horizon: int, react_dates: list[str]):
    prices = _prices(n=12)
    ctx = FeatureContext(prices, pd.DataFrame({"date": prices["date"], "mkt_logret": 0.0}), None, [], None,
                         earnings=pd.DataFrame({"ticker": "AAA", "reaction_date": pd.to_datetime(react_dates)}),
                         origin=origin, horizon=horizon)
    return EarningsCalendarFeatures().build(ctx).reset_index()


def test_calendar_features_flag_the_first_session_of_the_window():
    day = DAYS[5]
    open_rows = _cal_features("open", 1, [str(day.date())])
    close_rows = _cal_features("close", 1, [str(day.date())])
    assert open_rows.loc[open_rows["date"] == day, "cal_reaction_today"].item() == 1.0
    assert open_rows["cal_reaction_today"].sum() == 1.0
    # predicting at the close of the previous day, the reaction is the *next* session
    assert close_rows.loc[close_rows["date"] == DAYS[4], "cal_reaction_today"].item() == 1.0
    assert close_rows["cal_reaction_today"].sum() == 1.0


def test_calendar_features_window_and_distances():
    day = DAYS[5]
    rows = _cal_features("open", 3, [str(day.date())]).set_index("date")
    assert rows.loc[DAYS[3], "cal_reaction_in_window"] == 1.0   # window days 3, 4, 5 contains the reaction
    assert rows.loc[DAYS[2], "cal_reaction_in_window"] == 0.0
    assert rows.loc[DAYS[2], "cal_days_to_next"] == 3.0
    assert rows.loc[DAYS[7], "cal_days_since_last"] == 2.0
    assert rows.loc[DAYS[7], "cal_days_to_next"] == 30.0         # nothing scheduled afterwards: capped
    assert rows.loc[DAYS[0], "cal_days_since_last"] == 63.0       # nothing before: capped


def test_announcements_before_the_first_price_row_do_not_flag_the_first_row():
    rows = _cal_features("open", 1, ["2020-01-02"])
    assert rows["cal_reaction_today"].sum() == 0.0


# ---------------------------------------------------------------- event tags
@pytest.mark.parametrize("headline,tag", [
    ("Apple beats estimates as quarterly profit jumps", "earnings"),
    ("Company raises full-year guidance", "guidance"),
    ("Pfizer agrees to buy rival in $5 billion deal", "mna"),
    ("Analyst upgrades stock, raises price target", "analyst"),
    ("SEC probe into accounting fraud widens", "legal"),
    ("Board approves $2 billion buyback", "capital"),
    ("CEO steps down after ten years", "management"),
    ("Firm unveils new chip", "product"),
])
def test_tags_fire_on_obvious_headlines(headline, tag):
    assert tag_headlines(pd.Series([headline]))[tag].iloc[0]


def test_tags_stay_quiet_on_unrelated_headlines():
    assert not tag_headlines(pd.Series(["The weather in town is pleasant", ""])).to_numpy().any()
    assert list(tag_headlines(pd.Series(["x"])).columns) == TAG_NAMES


# ---------------------------------------------------------------- timed news source
def test_timed_news_source_reads_aliases_converts_time_zones_and_filters(tmp_path):
    path = tmp_path / "news.csv"
    pd.DataFrame({
        "Symbol": ["aapl", "msft", "xyz"],
        "Date Time": ["2024-03-12 08:00:00", "2024-03-12 09:00:00", "2024-03-12 09:00:00"],
        "Time Zone": ["America/New_York", "UTC", "UTC"],
        "Story Headline": ["Apple news", "Microsoft news", "Other"],
    }).to_csv(path, index=False)
    out = TimedNewsSource(path, tickers=["AAPL", "MSFT"]).load().sort_values("ticker").reset_index(drop=True)
    assert out["ticker"].tolist() == ["AAPL", "MSFT"]
    assert out["published_at"].tolist() == [pd.Timestamp("2024-03-12 12:00"), pd.Timestamp("2024-03-12 09:00")]  # 08:00 ET = 12:00 UTC
    assert out["has_time"].all()


def test_timed_news_source_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"ticker": ["A"], "headline": ["x"]}).to_csv(path, index=False)
    with pytest.raises(Exception, match="published_at"):
        TimedNewsSource(path).load()


# ---------------------------------------------------------------- the panel, end to end
@pytest.fixture(scope="module")
def open_setup(world):
    cfg = small_config(target={"origin": "open"}, features={"use_tags": True})
    first = world.prices["date"].min()
    rows = []
    for ticker, g in world.prices.groupby("ticker"):
        for d in g["date"].iloc[80::63]:
            rows.append((ticker, d + pd.Timedelta(hours=12), "bmo"))  # 08:00 ET: before the open
    earnings = pd.DataFrame(rows, columns=["ticker", "announced_at", "session"])
    panel, prepared = build_panel(cfg, world.news, world.prices, world.tickers, world.metadata, earnings=earnings)
    return cfg, earnings, panel, prepared


def test_open_panel_has_all_new_blocks_and_no_target_columns_in_feature_sets(open_setup):
    from newsgate.features.sets import columns_for

    _, _, panel, _ = open_setup
    assert any(c.startswith("cal_") for c in panel.columns) and any(c.startswith("tag_") for c in panel.columns)
    price_only = columns_for(panel.columns, "price_only")
    news = columns_for(panel.columns, "price_news")
    assert any(c.startswith("cal_") for c in price_only)          # the baseline knows the earnings calendar
    assert set(price_only) < set(news)
    assert not any(c.startswith("tgt_") for c in news)
    assert (panel["tgt_end_date"].dropna() >= panel["date"][panel["tgt_end_date"].notna()]).all()


def test_open_panel_price_features_are_the_previous_sessions_values(cfg, world, open_setup):
    _, _, open_panel, _ = open_setup
    close_panel, _ = build_panel(cfg, world.news, world.prices, world.tickers, world.metadata)
    a = close_panel[["ticker", "date", "px_ret_0", "px_vol_20"]].sort_values(["ticker", "date"])
    a[["prev_ret", "prev_vol"]] = a.groupby("ticker")[["px_ret_0", "px_vol_20"]].shift(1)
    b = open_panel[["ticker", "date", "px_ret_0", "px_vol_20"]]
    merged = b.merge(a[["ticker", "date", "prev_ret", "prev_vol"]], on=["ticker", "date"]).dropna()
    assert len(merged) > 1000
    assert np.allclose(merged["px_ret_0"], merged["prev_ret"]) and np.allclose(merged["px_vol_20"], merged["prev_vol"])


def test_open_panel_features_do_not_depend_on_future_prices_or_news(world, open_setup):
    cfg, earnings, panel, _ = open_setup
    dates = np.sort(panel["date"].unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    prices = world.prices[world.prices["date"] <= cutoff]
    news = world.news[world.news["published_at"] < cutoff + pd.Timedelta(days=1)]
    truncated, _ = build_panel(cfg, news, prices, world.tickers, world.metadata, earnings=earnings)
    # calendar features describe a schedule that is published in advance, so they are checked separately
    cols = [c for c in panel.columns if c.split("_")[0] in {"px", "att", "sent", "evt", "tag"}]
    key = ["ticker", "date"]
    left = panel[panel["date"] <= cutoff].set_index(key)[cols].sort_index()
    right = truncated[truncated["date"] <= cutoff].set_index(key)[cols].sort_index()
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-12)


def test_premarket_articles_are_visible_on_their_own_day_and_later_ones_are_not(open_setup):
    _, _, _, prepared = open_setup
    local = prepared["published_at"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    local_date = local.dt.tz_localize(None).dt.normalize()
    late = prepared[(minutes >= OPEN_MINUTES) & prepared["has_time"]]
    assert len(late) > 0 and (late["feature_date"] > local_date[late.index]).all()
    early = prepared[(minutes < OPEN_MINUTES) & prepared["has_time"] & local.dt.dayofweek.lt(5)]
    assert len(early) > 0 and (early["feature_date"] >= local_date[early.index]).all()
    assert (early["feature_date"] == local_date[early.index]).mean() > 0.9  # almost all use their own day


def test_origin_must_be_close_or_open():
    with pytest.raises(Exception, match="origin"):
        config_from_dict({"target": {"origin": "noon"}})
