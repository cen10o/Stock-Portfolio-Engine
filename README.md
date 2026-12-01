# Stock-Portfolio-Engine

An educational application to help first-time investors understand basic portfolio construction based on investment amount, user-selected risk profile, historical stock data, and portfolio diversification.

> **Educational use only.** The app does not give financial advice, does not execute trades, and does not guarantee any return. Past performance does not predict future results.

## Loom Demo
https://www.loom.com/share/a48d8207181b42e98d4e644cccb0076d

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Enter an amount, choose a risk profile in the sidebar, and press **Suggest a portfolio**.

Run the tests:

```bash
python -m pytest
```

## Features

| Requirement | Where |
|---|---|
| Enter investment amount and risk profile | Sidebar form |
| Reject blank, negative, zero and non-numeric amounts | `portfolio_engine/validation.py`, error shown at the top of the page |
| Ticker, company name, sector and historical return of each stock | **All 20 stocks** tab |
| Four stocks, at least three sectors, 100% of the money allocated | **Suggested portfolio** tab |
| Percentage and dollar allocation per stock | **Suggested portfolio** table and donut chart |
| Why each stock was picked, and how the risk profile shaped the result | **Suggested portfolio** tab, "Why these stocks?" |
| Comparison with an equal-weight portfolio (return and final value) | **Comparison & scenario** tab |
| What if every selected stock falls 10%? (loss and remaining value) | **Comparison & scenario** tab |
| Strategy explanation and limitations | **Strategy & limitations** tab |

## Data set

| | |
|---|---|
| **Source** | Yahoo Finance, through the [`yfinance`](https://github.com/ranaroussi/yfinance) library |
| **Prices** | Daily adjusted closing prices (`yf.download(..., auto_adjust=True)`, adjusted for splits and dividends) |
| **Period** | 2024-11-01 to 2026-10-30 (500 trading days, about two years) |
| **Stocks** | The 20 stocks from the project handout |
| **Sector labels** | `yf.Ticker(symbol).info["sector"]`, Yahoo Finance's own sector classification |
| **Files** | `data/prices.csv` (one column per ticker), `data/metadata.csv` (ticker, company, sector, industry, sector source) |

The app always reads the saved snapshot in `data/`, so every run uses the same numbers. To download it again:

```bash
python scripts/build_dataset.py
```

The date range is set in `portfolio_engine/universe.py` (`START_DATE`, `END_DATE`). If a newer snapshot is downloaded, the suggestions will change with it.

**Note on sectors.** Yahoo Finance uses its own sector names, which differ in wording from the GICS names in the handout: "Technology" for Information Technology, "Consumer Cyclical" for Consumer Discretionary, "Consumer Defensive" for Consumer Staples, "Healthcare" for Health Care, and "Financial Services" for Financials. The groupings of these 20 stocks are the same. The handout's GICS sector is kept in `metadata.csv` as `reference_sector`, and is used only if Yahoo Finance returns no sector for a stock (`sector_source` records which one was used). The data set covers 9 sectors.

**Ticker note.** Berkshire Hathaway Class B is shown as `BRK.B` but downloaded as `BRK-B`, the symbol Yahoo Finance uses.

## Calculations

| Measure | Formula |
|---|---|
| Historical return | (final adjusted close − initial adjusted close) ÷ initial adjusted close |
| Portfolio return | Σ (weightᵢ × historical returnᵢ), with weights adding up to 1 |
| Estimated final value | investment × (1 + portfolio return) |
| Annualized volatility | standard deviation of daily returns × √252 |
| Maximum drawdown | the largest fall from a previous peak, min(price ÷ running max − 1) |
| Annualized return | (1 + historical return)^(252 ÷ trading days) − 1 |
| Return per unit of risk | annualized return ÷ annualized volatility |
| 10% decline scenario | loss = 10% × amount invested, remaining = invested − loss |

Dollar amounts are split in whole cents, and any rounding remainder goes to the largest position, so the allocations always add up to exactly the amount entered.

## Suggestion strategy

1. **Measure** each of the 20 stocks: historical return, volatility, maximum drawdown, and return per unit of risk.
2. **Score** each stock from 0 to 1 by blending *percentile ranks* (1.0 = best of the 20 on that measure). Ranks put measures with different units on the same scale. The mix depends on the profile (see below).
3. **Select** the highest-scoring stock from each of four different sectors. That gives four sectors, more than the required three, so a bad year in one industry cannot hit the whole portfolio. If a data set ever had fewer than four sectors, the code allows a second stock per sector while keeping at least three sectors.
4. **Weight** the four stocks with the profile's rule. Each weight is kept between a floor and a cap: weights over a limit are fixed at it and the rest are re-scaled, until all are within limits.

### What the risk profiles mean

| Profile | Goal | Score mix | Weighting |
|---|---|---|---|
| **Conservative** | Protect what you have | 50% low volatility, 30% small drawdown, 20% return | Inverse volatility: steadier stocks get more money (15%–40% each) |
| **Balanced** | Reasonable growth without too much risk | 40% return per unit of risk, 30% return, 30% low volatility | Proportional to score, kept near even (20%–30% each) |
| **Growth** | Highest growth, accepting bigger swings | 70% return, 30% return per unit of risk | Proportional to past return: stronger performers get more money (10%–40% each) |

The investment amount does not change which stocks are picked, only the dollar amounts.

### Comparison benchmark

The suggested portfolio is compared with an **equal-weight portfolio of the same four stocks** (25% each), which isolates the effect of the weighting choice. An equal-weight portfolio of all 20 stocks is also shown for wider context. A growth chart shows how each would have changed over the period with buy-and-hold.

### Limitations

- All results come from one fixed historical period. Past returns do not predict future returns.
- Only 20 large U.S. stocks are considered: no bonds, cash, small companies or international stocks.
- Sector labels are approximate. Large companies such as Amazon and Alphabet do business in several sectors.
- The risk measures ignore correlation between stocks, valuation, debt and news.
- Fees, taxes and bid/ask spreads are ignored. Fractional shares are assumed.
- The portfolio is bought once and never rebalanced.
- The 10% scenario assumes every stock falls by exactly the same amount. Diversification does not help in that case. It helps when stocks move differently.

## Project structure

```
app.py                       Streamlit user interface
portfolio_engine/
  universe.py                20-stock universe, tickers, analysis dates
  data.py                    download, save, load and check the data snapshot
  analytics.py               returns, risk, portfolio return, allocation, 10% scenario
  strategy.py                scoring, selection, weighting, explanations
  validation.py              investment amount and risk profile validation
scripts/build_dataset.py     rebuild data/ from Yahoo Finance
data/                        saved snapshot (prices.csv, metadata.csv)
tests/                       pytest suite (synthetic data, plus headless UI tests)
```

## Testing

`python -m pytest` runs 136 tests:

- `test_analytics.py`: historical return, volatility, drawdown, portfolio return, cent-exact allocation, growth curve, and the 10% scenario.
- `test_strategy.py`: 4 stocks, at least 3 sectors and 100% allocation for every profile and many amounts. Also covers weight limits, profile behavior (conservative less volatile than growth), selection fallbacks and explanations.
- `test_validation.py`: blank, non-numeric, negative, zero, NaN/infinite and out-of-range amounts, plus risk profile checks.
- `test_data.py`: data-scope rules (20 stocks or fewer, at least 3 sectors, at least one year), snapshot loading, and a check of the saved data set.
- `test_app.py`: runs `app.py` headlessly with Streamlit's `AppTest`, for each profile and for invalid inputs.

Most tests use a seeded synthetic data set, so they run offline and give the same result every time.
