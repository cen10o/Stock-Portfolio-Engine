"""Loading and building the documented historical data set.

Data source: Yahoo Finance, accessed through the ``yfinance`` library.

* Prices: daily **adjusted** closing prices (``yf.download(..., auto_adjust=True)``,
  which adjusts the ``Close`` column for splits and dividends).
* Company name and sector: ``yf.Ticker(symbol).info["longName"]`` and
  ``["sector"]``. These are Yahoo Finance's own sector labels (for example
  "Technology", "Consumer Cyclical"), which differ slightly in wording from the
  GICS names in the project handout.

So that every run uses the same consistent data, the app reads a snapshot
saved to ``data/prices.csv`` and ``data/metadata.csv``. Rebuild the snapshot with
``python scripts/build_dataset.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .universe import BY_TICKER, BY_YAHOO_SYMBOL, END_DATE, START_DATE, UNIVERSE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_PATH = DATA_DIR / "prices.csv"
METADATA_PATH = DATA_DIR / "metadata.csv"

METADATA_COLUMNS = ["ticker", "company", "sector", "industry", "sector_source", "reference_sector"]


class DataUnavailableError(RuntimeError):
    """Raised when the price snapshot is missing or unusable."""


def download_prices(start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    """Download adjusted closing prices for the whole universe from Yahoo Finance.

    Returns a DataFrame indexed by date with one column per display ticker.
    """
    import yfinance as yf

    symbols = [s.yahoo_symbol for s in UNIVERSE]
    raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise DataUnavailableError("Yahoo Finance returned no price data.")
    close = raw["Close"].rename(columns=lambda sym: BY_YAHOO_SYMBOL[sym].ticker)
    close = close[[s.ticker for s in UNIVERSE]]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"
    return close.dropna(how="all")


def download_metadata() -> pd.DataFrame:
    """Fetch company name and sector for each stock from Yahoo Finance.

    If Yahoo Finance does not return a sector for a stock, the GICS sector from
    the project handout is used instead and ``sector_source`` records that.
    """
    import yfinance as yf

    rows = []
    for stock in UNIVERSE:
        try:
            info = yf.Ticker(stock.yahoo_symbol).info or {}
        except Exception:  # network or parsing problems: fall back below
            info = {}
        sector = info.get("sector")
        rows.append(
            {
                "ticker": stock.ticker,
                "company": info.get("longName") or stock.company,
                "sector": sector or stock.reference_sector,
                "industry": info.get("industry") or "",
                "sector_source": "Yahoo Finance (yfinance)" if sector else "Project handout (GICS)",
                "reference_sector": stock.reference_sector,
            }
        )
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def build_snapshot(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download prices and metadata and write them to ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    prices = download_prices()
    metadata = download_metadata()
    prices.round(6).to_csv(data_dir / PRICES_PATH.name)
    metadata.to_csv(data_dir / METADATA_PATH.name, index=False)
    return prices, metadata


def load_snapshot(
    prices_path: Path = PRICES_PATH, metadata_path: Path = METADATA_PATH
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the saved snapshot and check that it is usable."""
    if not prices_path.exists() or not metadata_path.exists():
        raise DataUnavailableError(
            "The data snapshot is missing. Run `python scripts/build_dataset.py` to create it."
        )
    prices = pd.read_csv(prices_path, index_col="Date", parse_dates=True).sort_index()
    metadata = pd.read_csv(metadata_path, keep_default_na=False)
    validate_dataset(prices, metadata)
    return prices, metadata


def validate_dataset(prices: pd.DataFrame, metadata: pd.DataFrame) -> None:
    """Check the project's data-scope rules: at most 20 stocks, at least 3
    sectors, at least one year of history, and no stock without prices."""
    if prices.shape[1] > 20:
        raise DataUnavailableError("The data set may contain at most 20 stocks.")
    unknown = set(prices.columns) - set(BY_TICKER)
    if unknown:
        raise DataUnavailableError(f"Unknown tickers in price data: {sorted(unknown)}")
    if metadata["sector"].nunique() < 3:
        raise DataUnavailableError("The data set must cover at least 3 sectors.")
    span_days = (prices.index.max() - prices.index.min()).days
    if span_days < 365:
        raise DataUnavailableError("At least one year of price history is required.")
    empty = [t for t in prices.columns if prices[t].dropna().empty]
    if empty:
        raise DataUnavailableError(f"No price data for: {empty}")
