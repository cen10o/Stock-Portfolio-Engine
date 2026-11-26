"""Return, risk and scenario calculations.

Required definitions from the project handout:

* Historical return = (final adjusted close - initial adjusted close) / initial adjusted close
* Portfolio return  = weighted sum of the individual stock returns
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def historical_return(prices: pd.Series) -> float:
    """(final adjusted close - initial adjusted close) / initial adjusted close."""
    series = prices.dropna()
    if len(series) < 2:
        raise ValueError("At least two prices are needed to compute a return.")
    initial, final = float(series.iloc[0]), float(series.iloc[-1])
    if initial <= 0:
        raise ValueError("The initial price must be positive.")
    return (final - initial) / initial


def annualized_volatility(prices: pd.Series) -> float:
    """Standard deviation of daily returns, scaled to one year (sqrt(252))."""
    daily = prices.dropna().pct_change().dropna()
    if len(daily) < 2:
        return 0.0
    return float(daily.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough fall during the period, as a negative fraction."""
    series = prices.dropna()
    if series.empty:
        return 0.0
    return float((series / series.cummax() - 1.0).min())


def annualized_return(prices: pd.Series) -> float:
    """Historical return converted to a per-year rate (compound)."""
    series = prices.dropna()
    total = historical_return(series)
    years = (len(series) - 1) / TRADING_DAYS_PER_YEAR
    if years <= 0:
        return total
    return float((1.0 + total) ** (1.0 / years) - 1.0)


def compute_stock_metrics(prices: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """One row per stock: name, sector, and the return and risk measures."""
    meta = metadata.set_index("ticker")
    rows = []
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        ann_ret = annualized_return(series)
        vol = annualized_volatility(series)
        rows.append(
            {
                "ticker": ticker,
                "company": meta.at[ticker, "company"],
                "sector": meta.at[ticker, "sector"],
                "start_price": float(series.iloc[0]),
                "end_price": float(series.iloc[-1]),
                "historical_return": historical_return(series),
                "annualized_return": ann_ret,
                "volatility": vol,
                "max_drawdown": max_drawdown(series),
                "return_to_risk": ann_ret / vol if vol > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def portfolio_return(weights: Mapping[str, float], returns: Mapping[str, float]) -> float:
    """Weighted sum of individual stock returns. Weights must add up to 1."""
    if not weights:
        raise ValueError("A portfolio needs at least one stock.")
    total_weight = sum(weights.values())
    if not np.isclose(total_weight, 1.0, atol=1e-9):
        raise ValueError(f"Weights must add up to 1 (got {total_weight:.6f}).")
    if any(w < 0 for w in weights.values()):
        raise ValueError("Weights cannot be negative.")
    return float(sum(w * returns[t] for t, w in weights.items()))


def equal_weights(tickers: list[str]) -> dict[str, float]:
    if not tickers:
        raise ValueError("A portfolio needs at least one stock.")
    return {t: 1.0 / len(tickers) for t in tickers}


def final_value(amount: float, port_return: float) -> float:
    """What ``amount`` would have grown to at the given portfolio return."""
    return amount * (1.0 + port_return)


def allocate_dollars(amount: float, weights: Mapping[str, float]) -> dict[str, float]:
    """Split ``amount`` by ``weights`` in whole cents so the parts add up exactly.

    Any rounding remainder (a few cents at most) goes to the largest position.
    """
    total_cents = int(round(amount * 100))
    cents = {t: int(np.floor(w * total_cents)) for t, w in weights.items()}
    remainder = total_cents - sum(cents.values())
    largest = max(weights, key=weights.get)
    cents[largest] += remainder
    return {t: c / 100 for t, c in cents.items()}


def portfolio_growth(prices: pd.DataFrame, weights: Mapping[str, float], amount: float) -> pd.Series:
    """Daily value of a buy-and-hold portfolio bought on the first day.

    Each stock receives ``amount * weight`` on day one and is then held. The
    last value equals ``final_value(amount, portfolio_return(...))``.
    """
    tickers = list(weights)
    sub = prices[tickers].dropna()
    normalized = sub / sub.iloc[0]
    w = pd.Series(weights)[tickers]
    return (normalized * w).sum(axis=1) * amount


def decline_scenario(
    allocations: Mapping[str, float], decline: float = 0.10
) -> tuple[pd.DataFrame, float, float]:
    """Apply the same percentage drop to every holding.

    Returns a per-stock table plus the total estimated loss and remaining value.
    """
    if not 0 <= decline <= 1:
        raise ValueError("The decline must be between 0% and 100%.")
    invested_total = round(float(sum(allocations.values())), 2)
    total_loss = round(invested_total * decline, 2)
    # Split the total loss in whole cents so the per-stock losses add up to it
    # exactly (rounding each stock separately can drift by a cent).
    if invested_total > 0 and total_loss > 0:
        shares = {t: v / invested_total for t, v in allocations.items()}
        losses = allocate_dollars(total_loss, shares)
    else:
        losses = {t: 0.0 for t in allocations}
    rows = [
        {"ticker": t, "invested": v, "loss": losses[t], "remaining": round(v - losses[t], 2)}
        for t, v in allocations.items()
    ]
    table = pd.DataFrame(rows).set_index("ticker")
    remaining = round(invested_total - total_loss, 2)
    return table, total_loss, remaining
