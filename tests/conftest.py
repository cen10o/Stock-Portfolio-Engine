"""Shared fixtures: a small, fully predictable synthetic data set (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.analytics import compute_stock_metrics
from portfolio_engine.universe import UNIVERSE

N_DAYS = 300


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """Prices for all 20 tickers over ~14 months.

    Each stock gets its own drift and noise level from a seeded generator, so
    the data has a realistic spread of returns and volatilities but the same
    values every run.
    """
    rng = np.random.default_rng(165)
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS)
    data = {}
    for i, stock in enumerate(UNIVERSE):
        drift = -0.0005 + 0.0001 * i
        vol = 0.008 + 0.0015 * ((i * 7) % 20)
        daily = rng.normal(drift, vol, N_DAYS)
        daily[0] = 0.0
        data[stock.ticker] = 100.0 * np.cumprod(1 + daily)
    return pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="Date"))


@pytest.fixture
def synthetic_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [s.ticker for s in UNIVERSE],
            "company": [s.company for s in UNIVERSE],
            "sector": [s.reference_sector for s in UNIVERSE],
            "industry": [""] * len(UNIVERSE),
            "sector_source": ["test"] * len(UNIVERSE),
            "reference_sector": [s.reference_sector for s in UNIVERSE],
        }
    )


@pytest.fixture
def metrics(synthetic_prices, synthetic_metadata) -> pd.DataFrame:
    return compute_stock_metrics(synthetic_prices, synthetic_metadata)
