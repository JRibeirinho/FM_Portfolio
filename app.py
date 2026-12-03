import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from funcoes import (BENCHMARK_TICKER, load_returns, risk_free_daily,
                     run_strategy, cumulative, performance_metrics)

st.set_page_config(page_title="Global Horizon 15", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1 { font-weight: 600; letter-spacing: -0.5px; }
h2, h3 { font-weight: 500; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.title("Global Horizon 15: portfolio vs benchmark")
st.caption("Daily data from Yahoo Finance (yfinance) and 3-month Euribor from the ECB. "
           "Same code as the group's notebook.")


@st.cache_data(show_spinner="Downloading data...")
def get_data():
    prices, returns = load_returns()
    rf = risk_free_daily(returns.index, "euribor")
    return returns, rf


returns, rf_d = get_data()
bench_ret = returns[BENCHMARK_TICKER].rename("Benchmark")

# ---------- Assumptions the user can change ----------
st.sidebar.header("Assumptions")
w_eq = st.sidebar.slider("Global equities (%)", 0, 100, 60, step=5)
w_gold = st.sidebar.slider("Gold (%)", 0, 100, 10, step=5)
w_bond = 100 - w_eq - w_gold
if w_bond < 0:
    st.sidebar.error("Equities + gold cannot exceed 100%.")
    st.stop()
st.sidebar.write(f"Euro govt bonds (remainder): **{w_bond}%**")

freq_label = st.sidebar.selectbox("Rebalancing", ["Yearly", "Quarterly", "Monthly", "Never"])
rebalance = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M", "Never": None}[freq_label]

include_costs = st.sidebar.checkbox("Include costs (transaction + gold custody)", value=True)
cost_bps = st.sidebar.number_input("Transaction cost (bps)", value=10, step=1,
                                   disabled=not include_costs)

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
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("Cumulative performance (start = 1)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cumulative(port_ret), label=col_p, color="#1f4e79", lw=1.8)
    ax.plot(cumulative(bench_ret), label=col_b, color="#c55a11", lw=1.4, ls="--")
    ax.axhline(1, color="grey", lw=0.6)
    ax.set_ylabel("Value (start = 1)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)

# ---------- Table ----------
NOT_PCT = ("Sharpe ratio", "Beta", "Information ratio")


def fmt(t):
    out = t.copy().astype(object)
    for row in t.index:
        for col in t.columns:
            v = t.loc[row, col]
            out.loc[row, col] = "n/a" if pd.isna(v) else (f"{v:.2f}" if row in NOT_PCT else f"{v:.2%}")
    return out


with c2:
    st.subheader("Performance measures")
    st.dataframe(fmt(table), use_container_width=True)
    st.caption(f"252 trading days per year. Beta is not annualized. "
               f"{len(turnover)} rebalancing dates in the sample.")
