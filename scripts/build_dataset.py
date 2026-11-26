"""Download the documented data set from Yahoo Finance and save it to data/.

Usage:  python scripts/build_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from portfolio_engine.data import METADATA_PATH, PRICES_PATH, build_snapshot, validate_dataset  # noqa: E402
from portfolio_engine.universe import END_DATE, START_DATE  # noqa: E402


def main() -> None:
    print(f"Downloading adjusted closes {START_DATE} to {END_DATE} (end exclusive) from Yahoo Finance...")
    prices, metadata = build_snapshot()
    validate_dataset(prices, metadata)
    print(f"Saved {prices.shape[0]} trading days x {prices.shape[1]} stocks to {PRICES_PATH}")
    print(f"Saved metadata for {len(metadata)} stocks to {METADATA_PATH}")
    print(metadata[["ticker", "company", "sector", "sector_source"]].to_string(index=False))


if __name__ == "__main__":
    main()
