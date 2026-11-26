"""The fixed 20-stock universe used by the application.

The tickers come from the project's "Recommended Stocks" list. Yahoo Finance
writes share-class tickers with a dash, so Berkshire Hathaway Class B is
fetched as ``BRK-B`` but displayed as ``BRK.B``.

``reference_sector`` is the GICS sector printed in the project handout. It is
kept only as a fallback and a cross-reference. The sector label the app uses
for diversification comes from the data source (Yahoo Finance via yfinance)
and is stored in ``data/metadata.csv`` (see ``portfolio_engine.data``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stock:
    ticker: str            # display ticker, e.g. "BRK.B"
    yahoo_symbol: str      # symbol yfinance understands, e.g. "BRK-B"
    company: str
    reference_sector: str  # GICS sector from the project handout


UNIVERSE: tuple[Stock, ...] = (
    Stock("AAPL", "AAPL", "Apple", "Information Technology"),
    Stock("MSFT", "MSFT", "Microsoft", "Information Technology"),
    Stock("NVDA", "NVDA", "NVIDIA", "Information Technology"),
    Stock("GOOGL", "GOOGL", "Alphabet", "Communication Services"),
    Stock("META", "META", "Meta Platforms", "Communication Services"),
    Stock("AMZN", "AMZN", "Amazon", "Consumer Discretionary"),
    Stock("TSLA", "TSLA", "Tesla", "Consumer Discretionary"),
    Stock("HD", "HD", "Home Depot", "Consumer Discretionary"),
    Stock("WMT", "WMT", "Walmart", "Consumer Staples"),
    Stock("COST", "COST", "Costco", "Consumer Staples"),
    Stock("PG", "PG", "Procter & Gamble", "Consumer Staples"),
    Stock("JNJ", "JNJ", "Johnson & Johnson", "Health Care"),
    Stock("UNH", "UNH", "UnitedHealth Group", "Health Care"),
    Stock("LLY", "LLY", "Eli Lilly", "Health Care"),
    Stock("JPM", "JPM", "JPMorgan Chase", "Financials"),
    Stock("V", "V", "Visa", "Financials"),
    Stock("BRK.B", "BRK-B", "Berkshire Hathaway (Class B)", "Financials"),
    Stock("CAT", "CAT", "Caterpillar", "Industrials"),
    Stock("XOM", "XOM", "Exxon Mobil", "Energy"),
    Stock("NEE", "NEE", "NextEra Energy", "Utilities"),
)

TICKERS: tuple[str, ...] = tuple(s.ticker for s in UNIVERSE)
BY_TICKER: dict[str, Stock] = {s.ticker: s for s in UNIVERSE}
BY_YAHOO_SYMBOL: dict[str, Stock] = {s.yahoo_symbol: s for s in UNIVERSE}

# Fixed analysis window for the documented snapshot (two full years).
# yfinance treats ``end`` as exclusive.
START_DATE = "2024-11-01"
END_DATE = "2026-11-01"
