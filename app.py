"""Stock Portfolio Engine: Streamlit front end.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio_engine.analytics import (
    compute_stock_metrics,
    decline_scenario,
    equal_weights,
    final_value,
    portfolio_growth,
    portfolio_return,
)
from portfolio_engine.data import DataUnavailableError, load_snapshot
from portfolio_engine.strategy import PROFILES, profile_effect_text, suggest_portfolio
from portfolio_engine.validation import RISK_PROFILES, InputError, parse_investment_amount, validate_risk_profile

# Categorical palette (validated for colour-vision deficiency, fixed order).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#a3a29c"
SLOT_COLORS = [BLUE, ORANGE, AQUA, YELLOW]
DECLINE = 0.10

st.set_page_config(page_title="Stock Portfolio Engine", page_icon="📈", layout="wide")


@st.cache_data(show_spinner="Loading historical data...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices, metadata = load_snapshot()
    return prices, metadata, compute_stock_metrics(prices, metadata)


def money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def style_chart(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


# --------------------------------------------------------------------------- header
st.title("📈 Stock Portfolio Engine")
st.caption(
    "An educational tool for first-time investors. It shows how risk, return and "
    "diversification relate, using past prices of 20 large U.S. companies."
)
st.warning(
    "**For education only.** This app does not give financial advice, does not place trades, "
    "and cannot guarantee any return. Past performance does not predict future results.",
    icon="⚠️",
)

try:
    prices, metadata, metrics = load_data()
except DataUnavailableError as exc:
    st.error(f"Could not load the data set: {exc}")
    st.stop()

start, end = prices.index.min(), prices.index.max()

# --------------------------------------------------------------------------- inputs
with st.sidebar:
    st.header("Your inputs")
    with st.form("inputs"):
        raw_amount = st.text_input(
            "Investment amount (USD)",
            value="10,000",
            help="Any amount from $1 to $1,000,000,000. Commas and a leading $ are fine.",
        )
        raw_profile = st.radio(
            "Risk profile",
            options=list(RISK_PROFILES),
            format_func=lambda p: PROFILES[p].name,
            index=1,
            captions=[PROFILES[p].summary for p in RISK_PROFILES],
        )
        st.form_submit_button("Suggest a portfolio", type="primary", width="stretch")

    st.divider()
    st.subheader("Data set")
    st.markdown(
        f"- **Source:** Yahoo Finance via `yfinance`\n"
        f"- **Prices:** daily adjusted close\n"
        f"- **Period:** {start:%b %d, %Y} to {end:%b %d, %Y} ({len(prices)} trading days)\n"
        f"- **Stocks:** {prices.shape[1]} across {metadata['sector'].nunique()} sectors\n"
        f"- **Sectors:** Yahoo Finance labels"
    )

errors = []
try:
    amount = parse_investment_amount(raw_amount)
except InputError as exc:
    errors.append(str(exc))
try:
    profile = validate_risk_profile(raw_profile)
except InputError as exc:
    errors.append(str(exc))

if errors:
    for message in errors:
        st.error(message, icon="🚫")
    st.info("Fix the input in the sidebar and press **Suggest a portfolio**.")
    st.stop()

suggestion = suggest_portfolio(metrics, amount, profile)
holdings = suggestion.holdings
tickers = holdings.index.tolist()
returns = metrics["historical_return"].to_dict()

eq4_weights = equal_weights(tickers)
eq4_return = portfolio_return(eq4_weights, returns)
eq20_weights = equal_weights(metrics.index.tolist())
eq20_return = portfolio_return(eq20_weights, returns)

tab_portfolio, tab_compare, tab_stocks, tab_strategy = st.tabs(
    ["Suggested portfolio", "Comparison & scenario", "All 20 stocks", "Strategy & limitations"]
)

# --------------------------------------------------------------------------- tab 1
with tab_portfolio:
    st.subheader(f"{suggestion.profile.name} portfolio for {money(amount)}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks", len(holdings))
    c2.metric("Sectors", holdings["sector"].nunique())
    c3.metric("Historical portfolio return", f"{suggestion.portfolio_return:+.2%}")
    c4.metric(
        "Estimated final value",
        money(final_value(amount, suggestion.portfolio_return)),
        delta=money(final_value(amount, suggestion.portfolio_return) - amount),
    )

    left, right = st.columns([3, 2])
    with left:
        table = pd.DataFrame(
            {
                "Ticker": holdings.index,
                "Company": holdings["company"].values,
                "Sector": holdings["sector"].values,
                "Allocation %": (holdings["weight"] * 100).values,
                "Allocation $": holdings["dollars"].values,
                "Historical return": (holdings["historical_return"] * 100).values,
                "Volatility": (holdings["volatility"] * 100).values,
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Allocation %": st.column_config.NumberColumn(format="%.2f%%"),
                "Allocation $": st.column_config.NumberColumn(format="$%,.2f"),
                "Historical return": st.column_config.NumberColumn(format="%+.2f%%"),
                "Volatility": st.column_config.NumberColumn(format="%.1f%%", help="Annualized standard deviation of daily returns"),
            },
        )
        total_pct = holdings["weight"].sum() * 100
        total_dollars = holdings["dollars"].sum()
        st.caption(f"Total allocated: **{total_pct:.2f}%** = **{money(total_dollars)}** of {money(amount)}.")

    with right:
        fig = go.Figure(
            go.Pie(
                labels=tickers,
                values=holdings["dollars"],
                hole=0.55,
                sort=False,
                marker=dict(colors=SLOT_COLORS, line=dict(color="white", width=2)),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>%{value:$,.2f} (%{percent})<extra></extra>",
            )
        )
        fig.update_layout(title="Allocation", showlegend=False)
        st.plotly_chart(style_chart(fig, 320), width="stretch")

    st.markdown("#### Why these stocks?")
    for t in tickers:
        row = holdings.loc[t]
        st.markdown(f"**{t} · {row['company']}** ({row['weight']:.1%}, {money(row['dollars'])})  \n{suggestion.reasons[t]}")

    st.markdown("#### How your risk profile shaped this")
    st.info(profile_effect_text(suggestion, metrics))

# --------------------------------------------------------------------------- tab 2
with tab_compare:
    st.subheader("Suggested vs. equal-weight portfolio")
    st.caption(
        "The equal-weight portfolio holds the **same four stocks**, 25% each, so the difference "
        "shows the effect of the allocation alone. An equal-weight portfolio of all 20 stocks is "
        "shown for wider context."
    )

    comparison = pd.DataFrame(
        {
            "Portfolio": [
                f"Suggested ({suggestion.profile.name})",
                "Equal-weight, same 4 stocks",
                "Equal-weight, all 20 stocks",
            ],
            "Historical return": [suggestion.portfolio_return * 100, eq4_return * 100, eq20_return * 100],
            "Invested": [amount] * 3,
            "Estimated final value": [
                final_value(amount, suggestion.portfolio_return),
                final_value(amount, eq4_return),
                final_value(amount, eq20_return),
            ],
        }
    )
    comparison["Gain / loss"] = comparison["Estimated final value"] - comparison["Invested"]
    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "Historical return": st.column_config.NumberColumn(format="%+.2f%%"),
            "Invested": st.column_config.NumberColumn(format="$%,.2f"),
            "Estimated final value": st.column_config.NumberColumn(format="$%,.2f"),
            "Gain / loss": st.column_config.NumberColumn(format="$%,.2f"),
        },
    )
    diff = final_value(amount, suggestion.portfolio_return) - final_value(amount, eq4_return)
    better = "more" if diff >= 0 else "less"
    st.markdown(
        f"Over this period the suggested weights would have ended with **{money(abs(diff))} {better}** "
        f"than splitting the same four stocks evenly."
    )

    growth = pd.DataFrame(
        {
            "Suggested": portfolio_growth(prices, suggestion.weights, amount),
            "Equal-weight (same 4)": portfolio_growth(prices, eq4_weights, amount),
            "Equal-weight (all 20)": portfolio_growth(prices, eq20_weights, amount),
        }
    )
    fig = go.Figure()
    for name, color in zip(growth.columns, [BLUE, ORANGE, AQUA]):
        fig.add_trace(
            go.Scatter(
                x=growth.index, y=growth[name], name=name, mode="lines",
                line=dict(color=color, width=2),
                hovertemplate="%{y:$,.2f}",
            )
        )
    fig.update_layout(title=f"Growth of {money(amount)} (buy and hold)", hovermode="x unified", yaxis_tickprefix="$")
    st.plotly_chart(style_chart(fig, 420), width="stretch")

    st.divider()
    st.subheader(f"Scenario: what if every selected stock fell {DECLINE:.0%}?")
    scenario_table, total_loss, remaining = decline_scenario(suggestion.allocations, DECLINE)
    s1, s2, s3 = st.columns(3)
    s1.metric("Invested", money(amount))
    s2.metric("Estimated loss", money(-total_loss))
    s3.metric("Remaining value", money(remaining), delta=f"-{DECLINE:.0%}", delta_color="inverse")

    sc_left, sc_right = st.columns([2, 3])
    with sc_left:
        st.dataframe(
            scenario_table.reset_index().rename(
                columns={"ticker": "Ticker", "invested": "Invested", "loss": "Loss", "remaining": "Remaining"}
            ),
            hide_index=True,
            width="stretch",
            column_config={c: st.column_config.NumberColumn(format="$%,.2f") for c in ["Invested", "Loss", "Remaining"]},
        )
    with sc_right:
        fig = go.Figure(
            [
                go.Bar(name="Before", x=scenario_table.index, y=scenario_table["invested"], marker_color=BLUE,
                       hovertemplate="%{x}: %{y:$,.2f}<extra>Before</extra>"),
                go.Bar(name=f"After {DECLINE:.0%} drop", x=scenario_table.index, y=scenario_table["remaining"],
                       marker_color=ORANGE, hovertemplate="%{x}: %{y:$,.2f}<extra>After</extra>"),
            ]
        )
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, yaxis_tickprefix="$")
        st.plotly_chart(style_chart(fig, 300), width="stretch")
    st.caption(
        "When every stock falls by the same percentage, diversification does not help: the whole "
        "portfolio falls by that percentage too. Diversification protects you when stocks move "
        "*differently*, for example when one sector drops while others hold steady."
    )

# --------------------------------------------------------------------------- tab 3
with tab_stocks:
    st.subheader("Historical analysis of all 20 stocks")
    st.caption(
        f"Historical return = (final adjusted close − initial adjusted close) ÷ initial adjusted close, "
        f"from {start:%b %d, %Y} to {end:%b %d, %Y}. Sector labels come from Yahoo Finance."
    )
    scores = suggestion.scores
    all_table = pd.DataFrame(
        {
            "Ticker": metrics.index,
            "Company": metrics["company"].values,
            "Sector": metrics["sector"].values,
            "Start price": metrics["start_price"].values,
            "End price": metrics["end_price"].values,
            "Historical return": (metrics["historical_return"] * 100).values,
            "Volatility": (metrics["volatility"] * 100).values,
            "Max drawdown": (metrics["max_drawdown"] * 100).values,
            f"{suggestion.profile.name} score": scores.loc[metrics.index, "score"].values,
            "Selected": ["✅" if t in tickers else "" for t in metrics.index],
        }
    ).sort_values("Historical return", ascending=False)
    st.dataframe(
        all_table,
        hide_index=True,
        width="stretch",
        height=740,
        column_config={
            "Start price": st.column_config.NumberColumn(format="$%.2f"),
            "End price": st.column_config.NumberColumn(format="$%.2f"),
            "Historical return": st.column_config.NumberColumn(format="%+.2f%%"),
            "Volatility": st.column_config.NumberColumn(format="%.1f%%"),
            "Max drawdown": st.column_config.NumberColumn(format="%.1f%%"),
            f"{suggestion.profile.name} score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )

    st.markdown("#### Risk vs. return")
    st.caption("Each dot is a stock. Further right means bigger price swings; higher means a bigger past return.")
    fig = go.Figure()
    for is_sel, color, name in [(False, GRAY, "Not selected"), (True, BLUE, "Selected")]:
        sub = metrics[metrics.index.isin(tickers) == is_sel]
        fig.add_trace(
            go.Scatter(
                x=sub["volatility"], y=sub["historical_return"], mode="markers+text", name=name,
                text=sub.index, textposition="top center",
                marker=dict(size=11 if is_sel else 9, color=color, line=dict(color="white", width=2)),
                customdata=sub[["company", "sector"]].values,
                hovertemplate="<b>%{text}</b> · %{customdata[0]}<br>%{customdata[1]}<br>"
                "Return %{y:+.1%}<br>Volatility %{x:.1%}<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title="Annualized volatility (risk)", yaxis_title="Historical return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(style_chart(fig, 460), width="stretch")

    st.markdown("#### Sectors in the data set")
    sector_counts = metadata.groupby("sector")["ticker"].apply(lambda s: ", ".join(s)).reset_index()
    sector_counts.columns = ["Sector (Yahoo Finance)", "Stocks"]
    st.dataframe(sector_counts, hide_index=True, width="stretch")

# --------------------------------------------------------------------------- tab 4
with tab_strategy:
    st.subheader("How the suggestion strategy works")
    st.markdown(
        """
1. **Measure each stock** over the data period: historical return, annualized volatility (how much the
   price swings day to day), maximum drawdown (the worst fall from a peak), and return per unit of risk.
2. **Score each stock from 0 to 1** using a mix of *percentile ranks* that depends on your risk profile.
   A percentile rank of 1.0 means the best of the 20 on that measure.
3. **Pick four stocks**: the highest-scoring stock from each of four different sectors. That beats the
   three-sector minimum and keeps one industry's bad year from hitting the whole portfolio.
4. **Split the money** with the profile's weighting rule, keeping each stock between a floor and a cap
   so no stock dominates. Dollar amounts are rounded to cents and always add up to 100% of your investment.
"""
    )
    profile_rows = []
    for key in RISK_PROFILES:
        rules = PROFILES[key]
        mix = ", ".join(
            f"{int(w * 100)}% {('low ' if not hib and col == 'volatility' else '')}"
            f"{ {'volatility': 'volatility', 'max_drawdown': 'small drawdown', 'historical_return': 'return', 'return_to_risk': 'return/risk'}[col]}"
            for col, hib, w in rules.score_mix
        )
        profile_rows.append({"Profile": rules.name, "Meaning": rules.summary, "Score mix": mix, "Weighting": rules.weighting_text})
    st.dataframe(pd.DataFrame(profile_rows), hide_index=True, width="stretch")

    st.subheader("Limitations")
    st.markdown(
        """
- **The past does not predict the future.** Every number here comes from one fixed historical period. A stock
  that did well in it may do badly next.
- **Small, fixed universe.** Only 20 large U.S. companies are considered. Real diversification usually also
  includes bonds, smaller companies, international stocks and cash.
- **Sector labels are approximate.** Yahoo Finance's labels differ in wording from the official GICS standard,
  and companies like Amazon or Alphabet do business in several sectors.
- **Volatility is not the only risk.** The measures ignore valuation, debt, company news and how stocks move
  together (correlation).
- **No costs or taxes.** Returns ignore trading fees, taxes and the gap between buying and selling prices.
  Fractional shares are assumed, so any dollar amount can be invested exactly.
- **Buy and hold only.** The portfolio is bought on the first day and never rebalanced.
- **The 10% scenario is simplified.** Real declines rarely hit every stock by exactly the same amount.
"""
    )
