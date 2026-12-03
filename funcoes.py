import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
import io
import requests

TICKERS = {
    "IUSQ.DE": "Global equities (iShares MSCI ACWI)",
    "EUNH.DE": "Euro govt bonds (iShares Core EUR Govt Bond)",
    "4GLD.DE": "Gold (Xetra-Gold ETC)",
}
BENCHMARK_TICKER = "IUSQ.DE"
START = "2013-07-01"
END = "2026-12-01"
TRADING_DAYS = 252
GOLD_CUSTODY = 0.0036


def load_returns(start=START, end=END):
    raw = yf.download(list(TICKERS), start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"][list(TICKERS)].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index().dropna()
    returns = prices.pct_change().dropna()
    return prices, returns


ECB_HOSTS = [
    "https://data-api.ecb.europa.eu/service/data",
    "https://sdw-wsrest.ecb.europa.eu/service/data",
]


def load_ecb_monthly(flow, key):
    last_err = None
    for host in ECB_HOSTS:
        for attempt in range(2):
            try:
                resp = requests.get(f"{host}/{flow}/{key}",
                                    params={"format": "csvdata"},
                                    headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv"},
                                    timeout=30)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                s = pd.Series(df["OBS_VALUE"].astype(float).values,
                              index=pd.PeriodIndex(df["TIME_PERIOD"], freq="M"))
                return s.sort_index()
            except Exception as e:
                last_err = f"{host}: {type(e).__name__}: {e}"
                time.sleep(1)
    raise RuntimeError(f"ECB download failed. Last error: {last_err}")

def risk_free_daily(index, source="euribor"):
    if source != "euribor":
        return pd.Series(0.0, index=index, name="Risk-free (daily)")
    euribor = load_ecb_monthly("FM", "M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA")
    lagged = euribor.copy()
    lagged.index = lagged.index + 1          # taxa do mês m usa-se no mês m+1
    daily = (1 + lagged / 100) ** (1 / TRADING_DAYS) - 1
    rf = pd.Series(daily.reindex(index.to_period("M")).values, index=index,
                   name="Risk-free (daily)")
    return rf


def run_allocation(returns, target_weights, rebalance):
    w_target = pd.Series(target_weights)
    assert abs(w_target.sum() - 1) < 1e-9, "Weights must sum to 1"
    rets = returns[w_target.index].dropna()

    if rebalance is None:
        flag = pd.Series(False, index=rets.index)
    else:
        key = pd.Series(rets.index.to_period(rebalance), index=rets.index)
        flag = key != key.shift(-1)
        flag.iloc[-1] = False

    w = w_target.copy()
    port, turn = [], []
    for date, r in rets.iterrows():
        pr = (w * r).sum()
        port.append(pr)
        w = w * (1 + r) / (1 + pr)
        if flag.loc[date]:
            turn.append((date, (w - w_target).abs().sum() / 2))
            w = w_target.copy()
    portfolio_returns = pd.Series(port, index=rets.index, name="Portfolio")
    turnover = pd.Series(dict(turn), name="Turnover", dtype=float)
    return portfolio_returns, turnover


def apply_costs(portfolio_returns, turnover, cost_bps):
    cost = (2 * turnover * cost_bps / 10_000).reindex(portfolio_returns.index, fill_value=0)
    return (1 + portfolio_returns) * (1 - cost) - 1


def run_strategy(returns, weights, rebalance, cost_bps, include_costs):
    """Devolve os retornos diários da carteira (com ou sem custos) e o turnover."""
    if not include_costs:
        port, turn = run_allocation(returns, weights, rebalance)
        return port, turn
    net = returns.copy()
    net["4GLD.DE"] = (1 + net["4GLD.DE"]) * (1 - GOLD_CUSTODY / TRADING_DAYS) - 1
    port, turn = run_allocation(net, weights, rebalance)
    return apply_costs(port, turn, cost_bps).rename("Portfolio"), turn


def cumulative(rets):
    start_day = rets.index[0] - pd.Timedelta(days=1)
    return pd.concat([pd.Series(1.0, index=[start_day]), (1 + rets).cumprod()])


def performance_metrics(r, rb, rf_d, n=TRADING_DAYS):
    ex, exb = r - rf_d, rb - rf_d
    reg = stats.linregress(exb, ex)
    active = r - rb
    wealth = (1 + r).cumprod()
    years = len(r) / n
    vol = r.std() * np.sqrt(n)
    te = active.std() * np.sqrt(n)
    return {
        "Annualized average return": r.mean() * n,
        "Volatility": vol,
        "Sharpe ratio": ex.mean() * n / vol,
        "Alpha (annualized)": reg.intercept * n,
        "Beta": reg.slope,
        "Tracking error": te,
        "Information ratio": active.mean() * n / te if te > 1e-12 else np.nan,
        "Maximum drawdown": (wealth / wealth.cummax() - 1).min(),
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
    }
