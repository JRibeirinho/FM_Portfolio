import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Carteira vs benchmark", layout="wide")
st.title("Carteira vs benchmark")
st.caption("Dados de exemplo. Serão substituídos pelas funções do notebook.")

# ---------- Sidebar: assunção que o utilizador pode mudar ----------
st.sidebar.header("Assunções")
peso_acoes = st.sidebar.slider("Peso em ações (%)", 0, 100, 70, step=5) / 100
rf_anual = st.sidebar.number_input("Taxa sem risco anual (%)", value=2.0, step=0.5) / 100

# ---------- DADOS FALSOS (substituir pelas funções do notebook) ----------
@st.cache_data
def dados_falsos(peso_acoes):
    rng = np.random.default_rng(42)
    datas = pd.date_range("2015-01-31", "2025-12-31", freq="ME")
    bench = pd.Series(rng.normal(0.008, 0.045, len(datas)), index=datas)
    obrig = pd.Series(rng.normal(0.002, 0.012, len(datas)), index=datas)
    carteira = peso_acoes * bench + (1 - peso_acoes) * obrig
    return carteira, bench

carteira, bench = dados_falsos(peso_acoes)
PERIODOS_ANO = 12  # frequência mensal

# ---------- Métricas (estrutura final, só muda a origem dos dados) ----------
def metricas(r_p, r_b, rf_anual, periodos=PERIODOS_ANO):
    rf = rf_anual / periodos
    ret_anual = r_p.mean() * periodos
    vol_anual = r_p.std() * np.sqrt(periodos)
    sharpe = (r_p.mean() - rf) / r_p.std() * np.sqrt(periodos)
    cov = np.cov(r_p - rf, r_b - rf)
    beta = cov[0, 1] / cov[1, 1]  # não anualizado
    alfa = ((r_p - rf).mean() - beta * (r_b - rf).mean()) * periodos
    ativo = r_p - r_b
    ir = ativo.mean() / ativo.std() * np.sqrt(periodos)
    return {
        "Retorno anualizado": ret_anual,
        "Volatilidade anualizada": vol_anual,
        "Sharpe": sharpe,
        "Alfa (anualizado)": alfa,
        "Information ratio": ir,
        "Beta": beta,
    }

m_p = metricas(carteira, bench, rf_anual)
m_b = metricas(bench, bench, rf_anual)

# ---------- Gráfico: desempenho acumulado, ambos a começar em 1 ----------
acum_p = (1 + carteira).cumprod()
acum_b = (1 + bench).cumprod()
acum_p = pd.concat([pd.Series([1.0], index=[carteira.index[0] - pd.offsets.MonthEnd(1)]), acum_p])
acum_b = pd.concat([pd.Series([1.0], index=[bench.index[0] - pd.offsets.MonthEnd(1)]), acum_b])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Desempenho acumulado (início = 1)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(acum_p, label="Carteira")
    ax.plot(acum_b, label="Benchmark")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

with col2:
    st.subheader("Métricas")
    tabela = pd.DataFrame({"Carteira": m_p, "Benchmark": m_b})
    st.dataframe(tabela.style.format("{:.3f}"))
    st.caption("Beta não anualizado. Alfa, Sharpe e IR calculados com retornos mensais anualizados.")
