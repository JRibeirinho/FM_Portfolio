import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from funcoes import (BENCHMARK_TICKER, TRADING_DAYS, load_returns, risk_free_daily,
                     run_strategy, cumulative, performance_metrics)

st.set_page_config(page_title="Global Horizon 15", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

/* Inter everywhere (spans left out on purpose: Streamlit draws its icons with them) */
html, body, .stApp, button, input, select, textarea, label, p, li,
h1, h2, h3, h4, [data-testid="stMarkdownContainer"] {
    font-family: 'Inter', sans-serif;
}

/* Body text: Regular 400 */
p, li, label, [data-testid="stCaptionContainer"] { font-weight: 400; }

/* Titles: SemiBold 600 */
h1 { font-weight: 600; letter-spacing: -0.5px; }

/* Subtitles: Medium 500 */
h2, h3 { font-weight: 500; }

/* Tabs */
button[data-baseweb="tab"] { font-weight: 500; }

/* Numbers and financial values: Medium 500, aligned digits */
table td, table th,
[data-testid="stSliderThumbValue"],
[data-testid="stNumberInput"] input,
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}

.block-container { padding-top: 3.5rem; max-width: 1200px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

BG, FG, MUTED = "#F1F3F6", "#172B4D", "#556A82"
C_PORT, C_BENCH = "#172B4D", "#4A9190"

st.title("Global Horizon 15")
st.caption("Portfolio vs benchmark. Daily data from Yahoo Finance (yfinance) and "
           "3-month Euribor from the ECB.")


@st.cache_data(show_spinner="Downloading prices...", ttl=24 * 3600)
def get_returns():
    prices, returns = load_returns()
    return returns


@st.cache_data(show_spinner="Downloading Euribor...", ttl=24 * 3600)
def get_rf(_index):
    return risk_free_daily(_index, "euribor")


returns = get_returns()
bench_ret = returns[BENCHMARK_TICKER].rename("Benchmark")

try:
    rf_d = get_rf(returns.index)
    rf_note = None
except Exception as e:
    rf_d = risk_free_daily(returns.index, "zero")
    rf_note = ("The ECB Euribor download failed, so a 0% risk-free rate is being used. "
               "Sharpe ratio and alpha will differ from the notebook. "
               f"Details: {e}")

if rf_note:
    st.warning(rf_note)

# ---------- Assumptions the user can change ----------
st.subheader("Assumptions")

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("**Allocation**")
        w_eq = st.slider("Global equities (%)", 0, 100, 60, step=5)
        max_gold = 100 - w_eq
        w_gold = st.slider("Gold (%)", 0, max(max_gold, 5), min(10, max_gold), step=5,
                           disabled=(max_gold == 0))
        w_gold = min(w_gold, max_gold)
        w_bond = 100 - w_eq - w_gold

        bar = (
            '<div style="display:flex;height:10px;border-radius:5px;overflow:hidden;'
            'margin:18px 0 10px 0;background:#E6E9F0;">'
            f'<div style="width:{w_eq}%;background:#172B4D;"></div>'
            f'<div style="width:{w_bond}%;background:#556A82;"></div>'
            f'<div style="width:{w_gold}%;background:#4A9190;"></div>'
            '</div>'
        )
        legend = (
            '<div style="display:flex;gap:24px;font-size:0.85rem;font-weight:500;">'
            f'<span style="color:#172B4D;">Equities {w_eq}%</span>'
            f'<span style="color:#556A82;">Bonds {w_bond}%</span>'
            f'<span style="color:#4A9190;">Gold {w_gold}%</span>'
            '</div>'
        )
        st.markdown(bar + legend, unsafe_allow_html=True)

    with right:
        st.markdown("**Implementation**")
        freq_label = st.radio("Rebalancing", ["Yearly", "Quarterly", "Monthly", "Never"],
                              horizontal=True)
        include_costs = st.toggle("Include costs", value=True,
                                  help="Transaction costs on each rebalancing and the 0.36% "
                                       "yearly custody fee on gold.")
        cost_bps = st.number_input("Transaction cost (bps)", value=10, step=1,
                                   min_value=0, disabled=not include_costs)

rebalance = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M", "Never": None}[freq_label]
weights = {"IUSQ.DE": w_eq / 100, "EUNH.DE": w_bond / 100, "4GLD.DE": w_gold / 100}

# ---------- Calculations (functions from the notebook) ----------
port_ret, turnover = run_strategy(returns, weights, rebalance, cost_bps, include_costs)

col_p = f"Portfolio ({w_eq}/{w_bond}/{w_gold})"
col_b = "Benchmark (100% IUSQ)"
m_p = performance_metrics(port_ret, bench_ret, rf_d)
m_b = performance_metrics(bench_ret, bench_ret, rf_d)
m_b["Beta"], m_b["Alpha (annualized)"], m_b["Information ratio"] = 1.0, 0.0, np.nan
table = pd.DataFrame({col_p: m_p, col_b: m_b})

# ---------- Shared helpers ----------
NOT_PCT = ("Sharpe ratio", "Beta", "Information ratio")
HIGHER_BETTER = ["Annualized average return", "Sharpe ratio", "Maximum drawdown", "CAGR"]
LOWER_BETTER = ["Volatility"]
GOOD = "background-color: #E3F1EE; color: #172B4D"   # subtle green
BAD = "background-color: #F9E8E6; color: #172B4D"    # subtle red


def shade(row):
    """Colours the better cell green and the worse one red, for comparable rows only."""
    styles = ["", ""]
    p, b = row.iloc[0], row.iloc[1]
    if row.name in HIGHER_BETTER + LOWER_BETTER and pd.notna(p) and pd.notna(b) and p != b:
        p_better = p > b if row.name in HIGHER_BETTER else p < b
        styles = [GOOD, BAD] if p_better else [BAD, GOOD]
    return styles


def fmt_value(row_name):
    return lambda v: "n/a" if pd.isna(v) else (f"{v:.2f}" if row_name in NOT_PCT else f"{v:.2%}")


def style_figure(fig, height):
    fig.update_layout(
        hovermode="x unified",
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(family="Inter, sans-serif", color=FG, size=12),
        margin=dict(l=10, r=10, t=10, b=10), height=height,
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=MUTED, tickfont=dict(color=MUTED),
                     hoverformat="%d %b %Y")
    fig.update_yaxes(gridcolor="#DDE1E8", zeroline=False, tickfont=dict(color=MUTED))
    return fig


# ---------- Highlight cards ----------
k1, k2, k3, k4 = st.columns(4)
k1.metric("CAGR", f"{m_p['CAGR']:.2%}",
          f"{(m_p['CAGR'] - m_b['CAGR']) * 100:+.2f} pp vs benchmark")
k2.metric("Sharpe ratio", f"{m_p['Sharpe ratio']:.2f}",
          f"{m_p['Sharpe ratio'] - m_b['Sharpe ratio']:+.2f} vs benchmark")
k3.metric("Maximum drawdown", f"{m_p['Maximum drawdown']:.2%}",
          f"{(m_p['Maximum drawdown'] - m_b['Maximum drawdown']) * 100:+.2f} pp vs benchmark")
k4.metric("Volatility", f"{m_p['Volatility']:.2%}",
          f"{(m_p['Volatility'] - m_b['Volatility']) * 100:+.2f} pp vs benchmark",
          delta_color="inverse")

tab_perf, tab_scen, tab_sim, tab_info = st.tabs(
    ["Performance", "Scenarios", "Investment simulator", "Assets & methodology"])

# =====================================================================
# TAB 1: PERFORMANCE
# =====================================================================
with tab_perf:
    st.subheader("Cumulative performance (start = 1)")
    cum_p, cum_b = cumulative(port_ret), cumulative(bench_ret)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum_b.index, y=cum_b.values, name=col_b, mode="lines",
                             line=dict(color=C_BENCH, width=1.8),
                             hovertemplate="%{y:.3f}"))
    fig.add_trace(go.Scatter(x=cum_p.index, y=cum_p.values, name=col_p, mode="lines",
                             line=dict(color=C_PORT, width=2.2),
                             hovertemplate="%{y:.3f}"))
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1)
    style_figure(fig, 420)
    fig.update_yaxes(tickformat=".1f")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Drawdowns")
    w_p = (1 + port_ret).cumprod()
    w_b = (1 + bench_ret).cumprod()
    dd_p = w_p / w_p.cummax() - 1
    dd_b = w_b / w_b.cummax() - 1

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd_b.index, y=dd_b.values, name=col_b, mode="lines",
                                line=dict(color=C_BENCH, width=1.5),
                                hovertemplate="%{y:.1%}"))
    fig_dd.add_trace(go.Scatter(x=dd_p.index, y=dd_p.values, name=col_p, mode="lines",
                                line=dict(color=C_PORT, width=2),
                                fill="tozeroy", fillcolor="rgba(23,43,77,0.12)",
                                hovertemplate="%{y:.1%}"))
    fig_dd.add_hline(y=-0.25, line_dash="dash", line_color=MUTED, line_width=1,
                     annotation_text="Client target (-25%)", annotation_position="bottom right",
                     annotation_font_color=MUTED)
    fig_dd.add_hline(y=-0.30, line_dash="dot", line_color=FG, line_width=1,
                     annotation_text="Client maximum (-30%)", annotation_position="bottom right",
                     annotation_font_color=FG)
    style_figure(fig_dd, 320)
    fig_dd.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig_dd, use_container_width=True, config={"displayModeBar": False})
    st.caption("Fall from the previous peak of cumulative performance. "
               "The dashed lines are the client's loss limits.")

    st.subheader("Performance measures")
    styled = table.style.apply(shade, axis=1)
    for row_name in table.index:
        styled = styled.format(fmt_value(row_name), subset=pd.IndexSlice[row_name, :])
    st.table(styled)
    st.caption(f"Green = better than the other column, red = worse. Colours are shown only for "
               f"rows where the two columns are directly comparable. "
               f"252 trading days per year. Beta is not annualized. "
               f"{len(turnover)} rebalancing dates in the sample.")

# =====================================================================
# TAB 2: SCENARIOS
# =====================================================================
with tab_scen:
    st.subheader("Compare scenarios")

    if "scenarios" not in st.session_state:
        st.session_state["scenarios"] = {}
    scenarios = st.session_state["scenarios"]

    default_name = (f"{w_eq}/{w_bond}/{w_gold}, {freq_label.lower()}, "
                    f"{'costs on' if include_costs else 'costs off'}")

    c_name, c_save, c_clear = st.columns([3, 1, 1], vertical_alignment="bottom")
    with c_name:
        scenario_name = st.text_input("Scenario name", value=default_name)
    with c_save:
        save_clicked = st.button("Save scenario", use_container_width=True)
    with c_clear:
        clear_clicked = st.button("Clear all", use_container_width=True)

    if clear_clicked:
        scenarios.clear()
        st.rerun()

    if save_clicked:
        name = scenario_name.strip() or default_name
        if len(scenarios) >= 6 and name not in scenarios:
            st.warning("You can keep up to 6 scenarios. Clear some before saving a new one.")
        else:
            scenarios[name] = {"metrics": m_p, "cum": cumulative(port_ret)}

    if not scenarios:
        st.info("Set the assumptions above and click 'Save scenario'. Change them and save "
                "again to compare the scenarios side by side.")
    else:
        selected = st.multiselect("Scenarios to compare", list(scenarios),
                                  default=list(scenarios))
        if selected:
            palette = ["#172B4D", "#4A9190", "#C97B3D", "#8A6FB0", "#B5485D", "#6B8E4E"]

            fig_sc = go.Figure()
            cum_bench = cumulative(bench_ret)
            fig_sc.add_trace(go.Scatter(x=cum_bench.index, y=cum_bench.values, name=col_b,
                                        mode="lines", hovertemplate="%{y:.3f}",
                                        line=dict(color=MUTED, width=1.4, dash="dash")))
            for i, n in enumerate(selected):
                s = scenarios[n]["cum"]
                fig_sc.add_trace(go.Scatter(x=s.index, y=s.values, name=n, mode="lines",
                                            hovertemplate="%{y:.3f}",
                                            line=dict(color=palette[i % len(palette)], width=2)))
            fig_sc.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1)
            style_figure(fig_sc, 380)
            fig_sc.update_yaxes(tickformat=".1f")
            st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False})

            comp = pd.DataFrame({n: scenarios[n]["metrics"] for n in selected})
            comp[col_b] = pd.Series(m_b)
            styled_comp = comp.style
            for row_name in comp.index:
                styled_comp = styled_comp.format(fmt_value(row_name),
                                                 subset=pd.IndexSlice[row_name, :])
            st.table(styled_comp)
            st.caption("Scenarios are kept only while this page stays open. "
                       "Reloading the page clears them.")

# =====================================================================
# TAB 3: INVESTMENT SIMULATOR
# =====================================================================
with tab_sim:
    st.subheader("Investment simulator")
    st.caption("Replays the historical sample of the backtest with your own amounts, using "
               "the allocation and cost assumptions chosen above. It is not a forecast.")

    s1, s2 = st.columns(2)
    with s1:
        initial = st.number_input("Initial investment (EUR)", min_value=0,
                                  max_value=1_000_000, value=10_000, step=1_000)
    with s2:
        monthly = st.number_input("Monthly contribution (EUR)", min_value=0,
                                  max_value=20_000, value=400, step=50)

    def grow(r, initial, monthly):
        """Value of the investment day by day. The initial amount is invested on the first
        day and each monthly contribution on the first trading day of every later month."""
        month = r.index.to_period("M")
        new_month = np.r_[False, (month[1:] != month[:-1])]
        values = np.empty(len(r))
        v = float(initial)
        for i, (ret, nm) in enumerate(zip(r.values, new_month)):
            if nm:
                v += monthly
            v *= (1 + ret)
            values[i] = v
        contributed = initial + monthly * np.cumsum(new_month)
        return (pd.Series(values, index=r.index),
                pd.Series(contributed, index=r.index))

    val_p, contributed = grow(port_ret, initial, monthly)
    val_b, _ = grow(bench_ret, initial, monthly)

    total_in = contributed.iloc[-1]
    n_years = len(port_ret) / TRADING_DAYS

    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio final value", f"{val_p.iloc[-1]:,.0f} €",
              f"{val_p.iloc[-1] - total_in:+,.0f} € vs money invested")
    c2.metric("Benchmark final value", f"{val_b.iloc[-1]:,.0f} €",
              f"{val_b.iloc[-1] - total_in:+,.0f} € vs money invested")
    c3.metric("Total invested", f"{total_in:,.0f} €",
              f"over {n_years:.1f} years")

    fig_sim = go.Figure()
    fig_sim.add_trace(go.Scatter(x=contributed.index, y=contributed.values,
                                 name="Money invested", mode="lines",
                                 line=dict(color=MUTED, width=1.4, dash="dot"),
                                 hovertemplate="%{y:,.0f} €"))
    fig_sim.add_trace(go.Scatter(x=val_b.index, y=val_b.values, name=col_b, mode="lines",
                                 line=dict(color=C_BENCH, width=1.8),
                                 hovertemplate="%{y:,.0f} €"))
    fig_sim.add_trace(go.Scatter(x=val_p.index, y=val_p.values, name=col_p, mode="lines",
                                 line=dict(color=C_PORT, width=2.2),
                                 hovertemplate="%{y:,.0f} €"))
    style_figure(fig_sim, 400)
    fig_sim.update_yaxes(tickformat=",.0f", ticksuffix=" €")
    st.plotly_chart(fig_sim, use_container_width=True, config={"displayModeBar": False})

    st.caption(f"Sample: {port_ret.index[0].date()} to {port_ret.index[-1].date()}. "
               "Values are in nominal euros, not adjusted for inflation. "
               "With no monthly contribution this is the notebook's 'EUR 10,000 becomes' "
               "(Section 5) when the same assumptions are used. "
               "Past performance does not guarantee future results.")

# =====================================================================
# TAB 4: ASSETS & METHODOLOGY
# =====================================================================
with tab_info:
    st.subheader("Asset details")

    ASSET_INFO = {
        "IUSQ.DE": ("iShares MSCI ACWI UCITS ETF (Acc)", "Growth", 0.0020),
        "EUNH.DE": ("iShares Core EUR Govt Bond UCITS ETF (Dist)", "Stability", 0.0007),
        "4GLD.DE": ("Xetra-Gold ETC", "Inflation and crisis hedge", 0.0036),
    }

    asset_rows = []
    for t, (fund, role, annual_cost) in ASSET_INFO.items():
        r = returns[t]
        wealth_t = (1 + r).cumprod()
        asset_rows.append({
            "Ticker": t,
            "Fund": fund,
            "Role": role,
            "Weight": weights[t],
            "Ongoing cost": annual_cost,
            "Annualized return": r.mean() * TRADING_DAYS,
            "Volatility": r.std() * np.sqrt(TRADING_DAYS),
            "Max drawdown": (wealth_t / wealth_t.cummax() - 1).min(),
        })
    assets_df = pd.DataFrame(asset_rows).set_index("Ticker")

    st.table(assets_df.style.format({
        "Weight": "{:.0%}", "Ongoing cost": "{:.2%}", "Annualized return": "{:.2%}",
        "Volatility": "{:.2%}", "Max drawdown": "{:.2%}",
    }))
    st.caption("Ongoing cost: fund TER for the two ETFs, custody fee for gold (charged by the "
               "broker, not included in the price). Return, volatility and drawdown are per "
               "asset, before the allocation rule and before costs, over the same sample as "
               "the portfolio.")

    # ---------- Excel download ----------
    assumptions_df = pd.DataFrame({
        "Value": [
            f"{w_eq}%", f"{w_bond}%", f"{w_gold}%", freq_label,
            "Yes" if include_costs else "No", cost_bps if include_costs else "n/a",
            "3-month Euribor (ECB)" if rf_note is None else "0% (ECB download failed)",
            str(returns.index[0].date()), str(returns.index[-1].date()), TRADING_DAYS,
        ]
    }, index=["Global equities", "Euro govt bonds", "Gold", "Rebalancing", "Costs included",
              "Transaction cost (bps)", "Risk-free rate", "Sample start", "Sample end",
              "Trading days per year"])

    daily_df = pd.concat([port_ret.rename("Portfolio"), bench_ret.rename("Benchmark"),
                          rf_d.rename("Risk-free (daily)")], axis=1)
    daily_df.index.name = "Date"

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        assumptions_df.to_excel(writer, sheet_name="Assumptions")
        table.to_excel(writer, sheet_name="Performance measures")
        assets_df.to_excel(writer, sheet_name="Asset details")
        daily_df.to_excel(writer, sheet_name="Daily returns")

    st.download_button(
        "Download results (Excel)",
        data=buffer.getvalue(),
        file_name="global_horizon_15_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # ---------- Methodology ----------
    st.subheader("Portfolio construction & methodology")
    st.markdown(f"""
**Assets** (Xetra listings, in EUR)
- Global equities: iShares MSCI ACWI UCITS ETF (Acc), `IUSQ.DE`
- Euro government bonds: iShares Core EUR Govt Bond UCITS ETF (Dist), `EUNH.DE`
- Gold: Xetra-Gold ETC, `4GLD.DE`

**Benchmark:** 100% `IUSQ.DE`, bought once and never traded.

**Data:** daily adjusted closing prices from Yahoo Finance (yfinance), dividends and
distributions reinvested. Sample from {returns.index[0].date()} to {returns.index[-1].date()}
({len(returns)} daily returns). Returns are simple daily returns.

**Allocation rule:** target weights set by the user, rebalanced at the chosen frequency on the
last trading day of each period. Between rebalancing dates the weights drift with prices. The
new weights only apply from the next day, so no future information is used.

**Risk-free rate:** 3-month Euribor from the ECB Data Portal API. The average rate of month *m*
is used as the risk-free rate during month *m+1*.

**Annualization:** 252 trading days. Average returns are multiplied by 252 and volatilities by
√252. Beta is not annualized.

**Costs (when switched on):**
- Transaction cost: 2 × one-way turnover × {cost_bps} bps, deducted from the portfolio return on
  each rebalancing date. The factor 2 is there because the client pays on both sales and purchases.
- Gold custody fee: 0.36% per year, deducted daily from the gold return before the allocation rule
  is applied.
- The benchmark has no extra costs, as the fund's ongoing charges are already in its price.

**Investment simulator:** the initial amount is invested on the first day and each monthly
contribution on the first trading day of every later month, in the same portfolio and benchmark
returns as above. Nominal euros, no taxes.

**Same code as the notebook:** the calculations come from the same functions, so the app and the
notebook give the same numbers for the same assumptions.
""")
