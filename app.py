import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from funcoes import (BENCHMARK_TICKER, load_returns, risk_free_daily,
                     run_strategy, cumulative, performance_metrics)

st.set_page_config(page_title="Global Horizon 15", layout="wide")
st.title("Global Horizon 15: carteira vs benchmark")
st.caption("Dados diários do Yahoo Finance (yfinance) e Euribor do BCE. "
           "Mesmo código do notebook do grupo.")


@st.cache_data(show_spinner="A descarregar dados...")
def get_data():
    prices, returns = load_returns()
    rf = risk_free_daily(returns.index, "euribor")
    return returns, rf


returns, rf_d = get_data()
bench_ret = returns[BENCHMARK_TICKER].rename("Benchmark")

# ---------- Assunções que o utilizador pode mudar ----------
st.sidebar.header("Assunções")
w_eq = st.sidebar.slider("Ações globais (%)", 0, 100, 60, step=5)
w_gold = st.sidebar.slider("Ouro (%)", 0, 100, 10, step=5)
w_bond = 100 - w_eq - w_gold
if w_bond < 0:
    st.sidebar.error("Ações + ouro não pode passar de 100%.")
    st.stop()
st.sidebar.write(f"Obrigações (resto): **{w_bond}%**")

freq_label = st.sidebar.selectbox("Rebalanceamento",
                                  ["Anual", "Trimestral", "Mensal", "Nunca"])
rebalance = {"Anual": "Y", "Trimestral": "Q", "Mensal": "M", "Nunca": None}[freq_label]

include_costs = st.sidebar.checkbox("Incluir custos (transação + custódia do ouro)", value=True)
cost_bps = st.sidebar.number_input("Custo de transação (bps)", value=10, step=1,
                                   disabled=not include_costs)

weights = {"IUSQ.DE": w_eq / 100, "EUNH.DE": w_bond / 100, "4GLD.DE": w_gold / 100}

# ---------- Cálculos (funções do notebook) ----------
port_ret, turnover = run_strategy(returns, weights, rebalance, cost_bps, include_costs)

col_p = f"Carteira ({w_eq}/{w_bond}/{w_gold})"
col_b = "Benchmark (100% IUSQ)"
m_p = performance_metrics(port_ret, bench_ret, rf_d)
m_b = performance_metrics(bench_ret, bench_ret, rf_d)
m_b["Beta"], m_b["Alpha (annualized)"], m_b["Information ratio"] = 1.0, 0.0, np.nan
table = pd.DataFrame({col_p: m_p, col_b: m_b})

# ---------- Gráfico ----------
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("Desempenho acumulado (início = 1)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cumulative(port_ret), label=col_p, lw=1.8)
    ax.plot(cumulative(bench_ret), label=col_b, lw=1.4, ls="--")
    ax.axhline(1, color="grey", lw=0.6)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    st.pyplot(fig)

# ---------- Tabela ----------
NOT_PCT = ("Sharpe ratio", "Beta", "Information ratio")
def fmt(t):
    out = t.copy().astype(object)
    for row in t.index:
        for col in t.columns:
            v = t.loc[row, col]
            out.loc[row, col] = "n/a" if pd.isna(v) else (f"{v:.2f}" if row in NOT_PCT else f"{v:.2%}")
    return out

with c2:
    st.subheader("Métricas")
    st.dataframe(fmt(table), use_container_width=True)
    st.caption(f"252 dias úteis por ano. Beta não anualizado. "
               f"{len(turnover)} datas de rebalanceamento.")
