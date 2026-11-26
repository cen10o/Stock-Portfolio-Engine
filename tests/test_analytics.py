import math

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.analytics import (
    allocate_dollars,
    annualized_volatility,
    compute_stock_metrics,
    decline_scenario,
    equal_weights,
    final_value,
    historical_return,
    max_drawdown,
    portfolio_growth,
    portfolio_return,
)


# ---------------------------------------------------------------- historical return
def test_historical_return_uses_first_and_last_price():
    prices = pd.Series([100.0, 90.0, 130.0, 125.0])
    assert historical_return(prices) == pytest.approx(0.25)


def test_historical_return_negative():
    assert historical_return(pd.Series([200.0, 150.0])) == pytest.approx(-0.25)


def test_historical_return_ignores_missing_values():
    prices = pd.Series([np.nan, 50.0, np.nan, 75.0, np.nan])
    assert historical_return(prices) == pytest.approx(0.5)


def test_historical_return_needs_two_prices():
    with pytest.raises(ValueError):
        historical_return(pd.Series([100.0]))


def test_historical_return_rejects_non_positive_start():
    with pytest.raises(ValueError):
        historical_return(pd.Series([0.0, 10.0]))


# ---------------------------------------------------------------- risk measures
def test_volatility_is_zero_for_constant_growth():
    prices = pd.Series(100 * 1.01 ** np.arange(50))
    assert annualized_volatility(prices) == pytest.approx(0.0, abs=1e-12)


def test_volatility_matches_manual_formula():
    prices = pd.Series([100.0, 102.0, 99.0, 101.0, 104.0])
    daily = prices.pct_change().dropna()
    assert annualized_volatility(prices) == pytest.approx(daily.std(ddof=1) * math.sqrt(252))


def test_max_drawdown():
    prices = pd.Series([100.0, 120.0, 90.0, 110.0, 130.0])
    assert max_drawdown(prices) == pytest.approx(90 / 120 - 1)


def test_max_drawdown_zero_when_always_rising():
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0])) == 0.0


def test_compute_stock_metrics_shape(metrics):
    assert len(metrics) == 20
    for col in ["company", "sector", "historical_return", "volatility", "max_drawdown", "return_to_risk"]:
        assert col in metrics.columns
    assert (metrics["volatility"] > 0).all()
    assert (metrics["max_drawdown"] <= 0).all()


def test_compute_stock_metrics_return_matches_definition(synthetic_prices, metrics):
    p = synthetic_prices["AAPL"]
    expected = (p.iloc[-1] - p.iloc[0]) / p.iloc[0]
    assert metrics.at["AAPL", "historical_return"] == pytest.approx(expected)


# ---------------------------------------------------------------- portfolio return
def test_portfolio_return_is_weighted_sum():
    weights = {"A": 0.5, "B": 0.3, "C": 0.2}
    returns = {"A": 0.10, "B": -0.20, "C": 0.40}
    assert portfolio_return(weights, returns) == pytest.approx(0.05 - 0.06 + 0.08)


def test_portfolio_return_rejects_weights_not_summing_to_one():
    with pytest.raises(ValueError):
        portfolio_return({"A": 0.5, "B": 0.4}, {"A": 0.1, "B": 0.1})


def test_portfolio_return_rejects_negative_weights():
    with pytest.raises(ValueError):
        portfolio_return({"A": 1.2, "B": -0.2}, {"A": 0.1, "B": 0.1})


def test_portfolio_return_rejects_empty():
    with pytest.raises(ValueError):
        portfolio_return({}, {})


def test_equal_weights():
    w = equal_weights(["A", "B", "C", "D"])
    assert w == {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}


def test_final_value():
    assert final_value(10_000, 0.15) == pytest.approx(11_500)
    assert final_value(10_000, -0.30) == pytest.approx(7_000)


# ---------------------------------------------------------------- dollar allocation
@pytest.mark.parametrize("amount", [1.0, 10.0, 999.99, 10_000.0, 12_345.67, 1_000_000_000.0])
def test_allocate_dollars_sums_exactly(amount):
    weights = {"A": 0.2936, "B": 0.2538, "C": 0.2511, "D": 0.2015}
    dollars = allocate_dollars(amount, weights)
    assert round(sum(dollars.values()), 2) == round(amount, 2)
    assert all(round(v, 2) == v for v in dollars.values())


def test_allocate_dollars_thirds():
    dollars = allocate_dollars(100.0, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    assert sorted(dollars.values()) == [33.33, 33.33, 33.34]


# ---------------------------------------------------------------- growth curve
def test_portfolio_growth_ends_at_final_value(synthetic_prices, metrics):
    weights = {"AAPL": 0.4, "JNJ": 0.3, "XOM": 0.2, "NEE": 0.1}
    curve = portfolio_growth(synthetic_prices, weights, 5_000)
    expected = final_value(5_000, portfolio_return(weights, metrics["historical_return"].to_dict()))
    assert curve.iloc[0] == pytest.approx(5_000)
    assert curve.iloc[-1] == pytest.approx(expected)


# ---------------------------------------------------------------- 10% scenario
def test_decline_scenario_ten_percent():
    allocations = {"A": 2500.0, "B": 2500.0, "C": 3000.0, "D": 2000.0}
    table, loss, remaining = decline_scenario(allocations, 0.10)
    assert loss == pytest.approx(1000.0)
    assert remaining == pytest.approx(9000.0)
    assert table.at["C", "loss"] == pytest.approx(300.0)
    assert table.at["C", "remaining"] == pytest.approx(2700.0)


def test_decline_scenario_loss_plus_remaining_equals_invested():
    allocations = {"A": 3333.33, "B": 3333.33, "C": 3333.34}
    _, loss, remaining = decline_scenario(allocations, 0.10)
    assert loss + remaining == pytest.approx(10_000.0)


def test_decline_scenario_per_stock_losses_add_up_to_total():
    # Each of these rounds up by half a cent if rounded on its own.
    allocations = {"A": 7344.45, "B": 6344.45, "C": 5655.55, "D": 5655.55}
    table, loss, remaining = decline_scenario(allocations, 0.10)
    assert loss == 2500.00
    assert remaining == 22500.00
    assert round(table["loss"].sum(), 2) == loss
    assert round(table["remaining"].sum(), 2) == remaining


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_decline_scenario_rejects_bad_decline(bad):
    with pytest.raises(ValueError):
        decline_scenario({"A": 100.0}, bad)
