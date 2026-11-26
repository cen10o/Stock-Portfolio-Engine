"""The portfolio suggestion strategy.

How it works, in three steps:

1. **Score** every stock from 0 to 1 with a profile-specific mix of percentile
   ranks. A percentile rank says where a stock sits among the 20 (1.0 = best of
   the group on that measure), so measures with different units can be blended.
2. **Select** the four highest-scoring stocks, taking at most one stock per
   sector. That gives four different sectors, more than the required three.
3. **Weight** the four stocks with a profile-specific rule, keeping every
   weight within a minimum and maximum so no single stock dominates.

What the profiles mean here:

* Conservative: prefer stocks whose prices moved least (low volatility) and fell
  least from their peak (small drawdown). More money goes to the steadiest stocks.
* Balanced: prefer stocks with the best return for each unit of risk taken.
  Money is split according to that score, within tight limits.
* Growth: prefer stocks with the highest past return and accept bigger swings.
  More money goes to the strongest past performers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analytics import allocate_dollars, portfolio_return
from .validation import validate_risk_profile

PORTFOLIO_SIZE = 4
MIN_SECTORS = 3


@dataclass(frozen=True)
class ProfileRules:
    name: str
    summary: str
    # weights applied to percentile ranks; each value is (column, higher_is_better, weight)
    score_mix: tuple[tuple[str, bool, float], ...]
    weighting: str          # "inverse_volatility" | "score" | "return"
    min_weight: float
    max_weight: float
    weighting_text: str


PROFILES: dict[str, ProfileRules] = {
    "conservative": ProfileRules(
        name="Conservative",
        summary="Protect what you have. Favors stocks whose prices were the most stable.",
        score_mix=(
            ("volatility", False, 0.50),
            ("max_drawdown", True, 0.30),   # drawdown is negative; closer to 0 is better
            ("historical_return", True, 0.20),
        ),
        weighting="inverse_volatility",
        min_weight=0.15,
        max_weight=0.40,
        weighting_text="Inverse volatility: the less a stock's price moved, the more money it gets (15%-40% each).",
    ),
    "balanced": ProfileRules(
        name="Balanced",
        summary="Seek reasonable growth without taking on too much risk.",
        score_mix=(
            ("return_to_risk", True, 0.40),
            ("historical_return", True, 0.30),
            ("volatility", False, 0.30),
        ),
        weighting="score",
        min_weight=0.20,
        max_weight=0.30,
        weighting_text="Score-based: higher-scoring stocks get a little more money, kept close to even (20%-30% each).",
    ),
    "growth": ProfileRules(
        name="Growth",
        summary="Aim for the highest growth and accept larger ups and downs.",
        score_mix=(
            ("historical_return", True, 0.70),
            ("return_to_risk", True, 0.30),
        ),
        weighting="return",
        min_weight=0.10,
        max_weight=0.40,
        weighting_text="Return-based: the higher a stock's past return, the more money it gets (10%-40% each).",
    ),
}

MEASURE_LABELS = {
    "volatility": "low volatility",
    "max_drawdown": "small drawdown",
    "historical_return": "high historical return",
    "return_to_risk": "high return per unit of risk",
}


@dataclass
class Suggestion:
    profile: ProfileRules
    amount: float
    holdings: pd.DataFrame            # one row per selected stock
    scores: pd.DataFrame              # every stock with its score and rank
    portfolio_return: float
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def weights(self) -> dict[str, float]:
        return self.holdings["weight"].to_dict()

    @property
    def allocations(self) -> dict[str, float]:
        return self.holdings["dollars"].to_dict()

    @property
    def sectors(self) -> list[str]:
        return self.holdings["sector"].tolist()


def score_stocks(metrics: pd.DataFrame, profile: str) -> pd.DataFrame:
    """Add a ``score`` column (0-1) and one ``rank_<measure>`` column per measure."""
    rules = PROFILES[validate_risk_profile(profile)]
    scored = metrics.copy()
    score = pd.Series(0.0, index=scored.index)
    for column, higher_is_better, weight in rules.score_mix:
        rank = scored[column].rank(pct=True, ascending=higher_is_better, method="average")
        scored[f"rank_{column}"] = rank
        score += weight * rank
    scored["score"] = score
    return scored.sort_values(["score", "historical_return"], ascending=[False, False])


def select_stocks(scored: pd.DataFrame, size: int = PORTFOLIO_SIZE, min_sectors: int = MIN_SECTORS) -> list[str]:
    """Pick the top ``size`` stocks by score, one per sector where possible.

    If there are fewer sectors than ``size``, a second stock per sector is
    allowed, but never fewer than ``min_sectors`` sectors overall.
    """
    if len(scored) < size:
        raise ValueError(f"Need at least {size} stocks to build a portfolio.")
    if scored["sector"].nunique() < min_sectors:
        raise ValueError(f"Need stocks from at least {min_sectors} sectors.")

    chosen: list[str] = []
    counts: dict[str, int] = {}
    # Pass 1: the best stock of each sector, in score order, until full.
    for ticker, row in scored.iterrows():
        if len(chosen) == size:
            break
        if row["sector"] not in counts:
            chosen.append(ticker)
            counts[row["sector"]] = 1
    # Pass 2 (only when there are fewer sectors than slots): fill with the
    # best remaining stocks, preferring the sectors with the fewest picks.
    while len(chosen) < size:
        rest = scored.drop(index=chosen)
        least = min(counts[s] for s in rest["sector"].unique())
        pick = rest[rest["sector"].map(counts) == least].index[0]
        chosen.append(pick)
        counts[scored.at[pick, "sector"]] += 1
    return chosen


def bounded_weights(raw: pd.Series, min_weight: float, max_weight: float) -> pd.Series:
    """Scale positive raw values to weights that add up to 1, with each weight
    held between ``min_weight`` and ``max_weight``.

    Weights that hit a limit are fixed there and the rest are re-scaled, which
    repeats until every weight is within its limits.
    """
    n = len(raw)
    if n == 0:
        raise ValueError("No stocks to weight.")
    if min_weight * n > 1 + 1e-12 or max_weight * n < 1 - 1e-12:
        raise ValueError("Weight limits cannot add up to 100%.")
    raw = raw.clip(lower=0).astype(float)
    if raw.sum() <= 0:
        raw = pd.Series(1.0, index=raw.index)

    weights = pd.Series(np.nan, index=raw.index)
    free = raw.index.tolist()
    for _ in range(n + 1):
        remaining = 1.0 - weights.drop(free).sum()
        trial = raw[free] / raw[free].sum() * remaining if raw[free].sum() > 0 else pd.Series(remaining / len(free), index=free)
        low = trial[trial < min_weight - 1e-12]
        high = trial[trial > max_weight + 1e-12]
        if low.empty and high.empty:
            weights[free] = trial
            break
        # fix one side at its limit, then re-scale the others
        fixed = high if not high.empty else low
        weights[fixed.index] = max_weight if not high.empty else min_weight
        free = [t for t in free if t not in fixed.index]
        if not free:
            break
    weights = weights.fillna(0.0)
    # remove floating-point drift so the weights add up to exactly 1
    weights[weights.idxmax()] += 1.0 - weights.sum()
    return weights


def compute_weights(selected: pd.DataFrame, rules: ProfileRules) -> pd.Series:
    if rules.weighting == "inverse_volatility":
        raw = 1.0 / selected["volatility"].replace(0, np.nan)
        raw = raw.fillna(raw.max() if raw.notna().any() else 1.0)
    elif rules.weighting == "score":
        raw = selected["score"]
    elif rules.weighting == "return":
        raw = selected["historical_return"].clip(lower=0) + 0.05  # small floor so losers still get the minimum
    else:
        raise ValueError(f"Unknown weighting rule: {rules.weighting}")
    return bounded_weights(raw, rules.min_weight, rules.max_weight)


def explain_selection(row: pd.Series, rules: ProfileRules, n_stocks: int) -> str:
    """Plain-English reason a stock was picked."""
    strengths = []
    for column, _, _ in rules.score_mix:
        rank = row[f"rank_{column}"]
        position = int(round((1 - rank) * n_stocks)) + 1
        if rank >= 0.6:
            strengths.append(f"{MEASURE_LABELS[column]} (#{min(position, n_stocks)} of {n_stocks})")
    strength_text = ", ".join(strengths) if strengths else "a good overall mix of the profile's measures"
    return (
        f"Highest-scoring {row['sector']} stock for a {rules.name.lower()} investor. "
        f"Strengths: {strength_text}. Over the period it returned {row['historical_return']:+.1%} "
        f"with {row['volatility']:.0%} annual volatility and a worst drop of {row['max_drawdown']:.0%}."
    )


def suggest_portfolio(metrics: pd.DataFrame, amount: float, profile: str) -> Suggestion:
    """Build the four-stock suggestion for ``amount`` dollars and a risk profile."""
    profile = validate_risk_profile(profile)
    if amount <= 0:
        raise ValueError("The investment amount must be positive.")
    rules = PROFILES[profile]

    scored = score_stocks(metrics, profile)
    tickers = select_stocks(scored)
    selected = scored.loc[tickers].copy()
    selected["weight"] = compute_weights(selected, rules)
    dollars = allocate_dollars(amount, selected["weight"].to_dict())
    selected["dollars"] = pd.Series(dollars)
    selected["shares"] = selected["dollars"] / selected["end_price"]
    selected = selected.sort_values("weight", ascending=False)

    scored["overall_rank"] = range(1, len(scored) + 1)
    reasons = {t: explain_selection(selected.loc[t], rules, len(scored)) for t in selected.index}
    port_ret = portfolio_return(selected["weight"].to_dict(), selected["historical_return"].to_dict())
    return Suggestion(
        profile=rules,
        amount=amount,
        holdings=selected,
        scores=scored,
        portfolio_return=port_ret,
        reasons=reasons,
    )


def profile_effect_text(suggestion: Suggestion, metrics: pd.DataFrame) -> str:
    """How the chosen profile shaped the result, compared with the universe."""
    rules = suggestion.profile
    h = suggestion.holdings
    w = h["weight"]
    avg_vol = float((w * h["volatility"]).sum())
    uni_vol = float(metrics["volatility"].mean())
    mix = ", ".join(f"{MEASURE_LABELS[c]} {int(wt * 100)}%" for c, _, wt in rules.score_mix)
    direction = "lower" if avg_vol < uni_vol else "higher"
    return (
        f"The **{rules.name}** profile scored every stock on: {mix}. "
        f"It then took the best stock from each of four different sectors. "
        f"{rules.weighting_text} "
        f"As a result, the portfolio's weighted average volatility is **{avg_vol:.0%}**, "
        f"{direction} than the 20-stock average of {uni_vol:.0%}."
    )
