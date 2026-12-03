import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from funcoes import (BENCHMARK_TICKER, load_returns, risk_free_daily,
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

/* Numbers and financial values: Medium 500, aligned digits */
table td, table th,
[data-testid="stSliderThumbValue"],
[data-testid="stNumberInput"] input {
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}

.block-container { padding-top: 3.5rem; max-width: 1200px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

BG, FG, MUTED = "#000000", "#f2f2f2", "#8a8a8a"
C_PORT, C_BENCH = "#4da3ff", "#ff9f43"

st.title("Global Horizon 15")
st.caption("Portfolio vs benchmark. Daily data from Yahoo Finance (yfinance) and "
           "3-month Euribor from the ECB. Same code as the group's notebook.")


@st.cache_data(show_spinner="Downloading data...")
def get_data():
    prices, returns = load_returns()
    rf = risk_free_daily(returns.index, "euribor")
    return returns, rf


returns, rf_d = get_data()
bench_ret = returns[BENCHMARK_TICKER].rename("Benchmark")

# ---------- Assumptions the user can change ----------
st.subheader("Assumptions")
a1, a2, a3, a4 = st.columns(4)
with a1:
    w_eq = st.slider("Global equities (%)", 0, 100, 60, step=5)
with a2:
    w_gold = st.slider("Gold (%)", 0, 100, 10, step=5)
    w_bond = 100 - w_eq - w_gold
with a3:
    freq_label = st.selectbox("Rebalancing", ["Yearly", "Quarterly", "Monthly", "Never"])
with a4:
    include_costs = st.checkbox("Include costs (transaction + gold custody)", value=True)
    cost_bps = st.number_input("Transaction cost (bps)", value=10, step=1,
                               disabled=not include_costs)

if w_bond < 0:
    st.error("Equities + gold cannot exceed 100%.")
    st.stop()
st.caption(f"Euro govt bonds (remainder): {w_bond}%")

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

# ---------- Chart ----------
st.subheader("Cumulative performance (start = 1)")
cum_p, cum_b = cumulative(port_ret), cumulative(bench_ret)

fig, ax = plt.subplots(figsize=(11, 4.2))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.plot(cum_b, color=C_BENCH, lw=1.3, alpha=0.95)
ax.plot(cum_p, color=C_PORT, lw=1.8)
ax.axhline(1, color=MUTED, lw=0.6, ls=":")

# direct labels at the end of each line (no legend box)
ax.annotate(f"Portfolio  {cum_p.iloc[-1]:.2f}", xy=(cum_p.index[-1], cum_p.iloc[-1]),
            xytext=(8, 0), textcoords="offset points", color=C_PORT,
            fontsize=9, va="center", annotation_clip=False)
ax.annotate(f"Benchmark  {cum_b.iloc[-1]:.2f}", xy=(cum_b.index[-1], cum_b.iloc[-1]),
            xytext=(8, 0), textcoords="offset points", color=C_BENCH,
            fontsize=9, va="center", annotation_clip=False)

for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED, length=0, labelsize=9)
ax.grid(axis="y", color="#222222", lw=0.6)
ax.set_axisbelow(True)
ax.set_ylabel("")
fig.subplots_adjust(left=0.04, right=0.86, top=0.97, bottom=0.08)
st.pyplot(fig)

# ---------- Table ----------
st.subheader("Performance measures")
NOT_PCT = ("Sharpe ratio", "Beta", "Information ratio")


def fmt(t):
    out = t.copy().astype(object)
    for row in t.index:
        for col in t.columns:
            v = t.loc[row, col]
            out.loc[row, col] = "n/a" if pd.isna(v) else (f"{v:.2f}" if row in NOT_PCT else f"{v:.2%}")
    return out


st.dataframe(fmt(table), use_container_width=True)
st.caption(f"252 trading days per year. Beta is not annualized. "
           f"{len(turnover)} rebalancing dates in the sample.")
