import pandas as pd
import pytest

from portfolio_engine.analytics import portfolio_return
from portfolio_engine.strategy import (
    PROFILES,
    bounded_weights,
    profile_effect_text,
    score_stocks,
    select_stocks,
    suggest_portfolio,
)

ALL_PROFILES = list(PROFILES)


# ---------------------------------------------------------------- portfolio rules
@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_portfolio_has_four_stocks(metrics, profile):
    s = suggest_portfolio(metrics, 10_000, profile)
    assert len(s.holdings) == 4
    assert s.holdings.index.is_unique


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_portfolio_has_at_least_three_sectors(metrics, profile):
    s = suggest_portfolio(metrics, 10_000, profile)
    assert s.holdings["sector"].nunique() >= 3


@pytest.mark.parametrize("profile", ALL_PROFILES)
@pytest.mark.parametrize("amount", [1.0, 333.33, 10_000.0, 98_765.43, 1_000_000_000.0])
def test_portfolio_allocates_100_percent(metrics, profile, amount):
    s = suggest_portfolio(metrics, amount, profile)
    assert s.holdings["weight"].sum() == pytest.approx(1.0, abs=1e-12)
    assert round(s.holdings["dollars"].sum(), 2) == round(amount, 2)
    assert (s.holdings["dollars"] >= 0).all()


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_weights_respect_profile_limits(metrics, profile):
    rules = PROFILES[profile]
    w = suggest_portfolio(metrics, 10_000, profile).holdings["weight"]
    assert (w >= rules.min_weight - 1e-9).all()
    assert (w <= rules.max_weight + 1e-9).all()


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_portfolio_return_matches_weighted_sum(metrics, profile):
    s = suggest_portfolio(metrics, 10_000, profile)
    expected = sum(s.holdings.at[t, "weight"] * metrics.at[t, "historical_return"] for t in s.holdings.index)
    assert s.portfolio_return == pytest.approx(expected)
    assert s.portfolio_return == pytest.approx(portfolio_return(s.weights, metrics["historical_return"].to_dict()))


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_every_selected_stock_has_an_explanation(metrics, profile):
    s = suggest_portfolio(metrics, 10_000, profile)
    assert set(s.reasons) == set(s.holdings.index)
    for t, text in s.reasons.items():
        assert s.holdings.at[t, "sector"] in text
    assert PROFILES[profile].name in profile_effect_text(s, metrics)


def test_suggestion_is_deterministic(metrics):
    a = suggest_portfolio(metrics, 10_000, "balanced")
    b = suggest_portfolio(metrics, 10_000, "balanced")
    pd.testing.assert_frame_equal(a.holdings, b.holdings)


def test_amount_does_not_change_which_stocks_are_picked(metrics):
    small = suggest_portfolio(metrics, 100, "growth")
    large = suggest_portfolio(metrics, 1_000_000, "growth")
    assert list(small.holdings.index) == list(large.holdings.index)


# ---------------------------------------------------------------- profiles behave differently
def test_conservative_is_less_volatile_than_growth(metrics):
    def weighted_vol(profile):
        h = suggest_portfolio(metrics, 10_000, profile).holdings
        return (h["weight"] * h["volatility"]).sum()

    assert weighted_vol("conservative") < weighted_vol("growth")


def test_growth_has_higher_historical_return_than_conservative(metrics):
    cons = suggest_portfolio(metrics, 10_000, "conservative").portfolio_return
    growth = suggest_portfolio(metrics, 10_000, "growth").portfolio_return
    assert growth > cons


def test_conservative_gives_more_money_to_steadier_stocks(metrics):
    h = suggest_portfolio(metrics, 10_000, "conservative").holdings
    unclamped = h[(h["weight"] > 0.15 + 1e-9) & (h["weight"] < 0.40 - 1e-9)]
    if len(unclamped) >= 2:
        ordered = unclamped.sort_values("volatility")
        assert ordered["weight"].is_monotonic_decreasing


def test_growth_gives_more_money_to_higher_returns(metrics):
    h = suggest_portfolio(metrics, 10_000, "growth").holdings
    ordered = h.sort_values("historical_return", ascending=False)
    assert ordered["weight"].is_monotonic_decreasing


# ---------------------------------------------------------------- scoring
def test_scores_between_zero_and_one(metrics):
    for profile in ALL_PROFILES:
        scored = score_stocks(metrics, profile)
        assert scored["score"].between(0, 1).all()
        assert scored["score"].is_monotonic_decreasing


def test_conservative_score_prefers_low_volatility():
    m = pd.DataFrame(
        {
            "sector": ["A", "B"],
            "historical_return": [0.10, 0.10],
            "volatility": [0.10, 0.50],
            "max_drawdown": [-0.10, -0.10],
            "return_to_risk": [1.0, 0.2],
        },
        index=["CALM", "WILD"],
    )
    assert score_stocks(m, "conservative").index[0] == "CALM"


def test_score_rejects_unknown_profile(metrics):
    with pytest.raises(ValueError):
        score_stocks(metrics, "yolo")


# ---------------------------------------------------------------- selection
def _scored(sectors):
    n = len(sectors)
    return pd.DataFrame({"sector": sectors, "score": [1 - i / n for i in range(n)]}, index=[f"S{i}" for i in range(n)])


def test_select_one_per_sector_when_possible():
    scored = _scored(["Tech", "Tech", "Tech", "Health", "Energy", "Utilities"])
    chosen = select_stocks(scored)
    assert chosen == ["S0", "S3", "S4", "S5"]


def test_select_falls_back_to_two_per_sector_with_three_sectors():
    scored = _scored(["Tech", "Tech", "Tech", "Health", "Health", "Energy"])
    chosen = select_stocks(scored)
    sectors = scored.loc[chosen, "sector"]
    assert len(chosen) == 4
    assert sectors.nunique() == 3


def test_select_rejects_too_few_sectors():
    with pytest.raises(ValueError):
        select_stocks(_scored(["Tech", "Tech", "Health", "Health"]))


def test_select_rejects_too_few_stocks():
    with pytest.raises(ValueError):
        select_stocks(_scored(["Tech", "Health", "Energy"]))


# ---------------------------------------------------------------- bounded weights
def test_bounded_weights_proportional_when_within_limits():
    w = bounded_weights(pd.Series([1.0, 1.0, 1.0, 1.0]), 0.1, 0.4)
    assert list(w) == pytest.approx([0.25] * 4)


def test_bounded_weights_caps_large_values():
    w = bounded_weights(pd.Series([100.0, 1.0, 1.0, 1.0], index=list("ABCD")), 0.1, 0.4)
    assert w["A"] == pytest.approx(0.4)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0.1 - 1e-12).all()


def test_bounded_weights_raises_floor():
    w = bounded_weights(pd.Series([0.0, 10.0, 10.0, 10.0], index=list("ABCD")), 0.15, 0.40)
    assert w["A"] == pytest.approx(0.15)
    assert w.sum() == pytest.approx(1.0)


def test_bounded_weights_all_zero_gives_equal():
    w = bounded_weights(pd.Series([0.0, 0.0, 0.0, 0.0]), 0.1, 0.4)
    assert list(w) == pytest.approx([0.25] * 4)


def test_bounded_weights_impossible_limits():
    with pytest.raises(ValueError):
        bounded_weights(pd.Series([1.0, 1.0, 1.0, 1.0]), 0.3, 0.4)


# ---------------------------------------------------------------- bad input
def test_suggest_rejects_bad_amount(metrics):
    with pytest.raises(ValueError):
        suggest_portfolio(metrics, -5, "balanced")


def test_suggest_rejects_bad_profile(metrics):
    with pytest.raises(ValueError):
        suggest_portfolio(metrics, 1000, "aggressive")
