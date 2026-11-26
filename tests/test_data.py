import pandas as pd
import pytest

from portfolio_engine.data import DataUnavailableError, load_snapshot, validate_dataset
from portfolio_engine.universe import BY_TICKER, UNIVERSE


def test_universe_meets_scope_rules():
    assert len(UNIVERSE) <= 20
    assert len({s.ticker for s in UNIVERSE}) == len(UNIVERSE)
    assert len({s.reference_sector for s in UNIVERSE}) >= 3
    assert BY_TICKER["BRK.B"].yahoo_symbol == "BRK-B"


def test_synthetic_dataset_is_valid(synthetic_prices, synthetic_metadata):
    validate_dataset(synthetic_prices, synthetic_metadata)


def test_rejects_short_history(synthetic_prices, synthetic_metadata):
    with pytest.raises(DataUnavailableError, match="one year"):
        validate_dataset(synthetic_prices.iloc[:100], synthetic_metadata)


def test_rejects_too_few_sectors(synthetic_prices, synthetic_metadata):
    meta = synthetic_metadata.assign(sector=["Tech", "Health"] * 10)
    with pytest.raises(DataUnavailableError, match="3 sectors"):
        validate_dataset(synthetic_prices, meta)


def test_rejects_unknown_ticker(synthetic_prices, synthetic_metadata):
    prices = synthetic_prices.rename(columns={"AAPL": "ZZZZ"})
    with pytest.raises(DataUnavailableError, match="Unknown"):
        validate_dataset(prices, synthetic_metadata)


def test_rejects_empty_stock(synthetic_prices, synthetic_metadata):
    prices = synthetic_prices.copy()
    prices["NEE"] = float("nan")
    with pytest.raises(DataUnavailableError, match="No price data"):
        validate_dataset(prices, synthetic_metadata)


def test_missing_snapshot_raises(tmp_path):
    with pytest.raises(DataUnavailableError, match="missing"):
        load_snapshot(tmp_path / "prices.csv", tmp_path / "metadata.csv")


def test_snapshot_round_trip(tmp_path, synthetic_prices, synthetic_metadata):
    synthetic_prices.to_csv(tmp_path / "prices.csv")
    synthetic_metadata.to_csv(tmp_path / "metadata.csv", index=False)
    prices, meta = load_snapshot(tmp_path / "prices.csv", tmp_path / "metadata.csv")
    pd.testing.assert_frame_equal(prices, synthetic_prices, check_freq=False)
    assert list(meta["ticker"]) == list(synthetic_metadata["ticker"])


def test_committed_snapshot_is_valid():
    """The data set shipped in data/ must load and meet the project rules."""
    prices, meta = load_snapshot()
    assert prices.shape[1] == 20
    assert meta["sector"].nunique() >= 3
    assert (prices.index.max() - prices.index.min()).days >= 365
    assert set(meta["ticker"]) == set(prices.columns)
