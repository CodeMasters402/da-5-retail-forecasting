import pandas as pd
import streamlit as st
from src.forecast import load_store_weekly

st.set_page_config(page_title="DA-5 Retail Sales Forecasting", layout="wide")
st.title("Retail Sales Forecasting — Walmart 45 Stores")
st.caption("SARIMA vs Prophet, 12-week forecasts. Backtest: last 12 weeks held out, holiday weeks weighted 5x (WMAE).")

g = load_store_weekly()
metrics = pd.read_csv("reports/backtest_metrics.csv")
forecasts = pd.read_csv("reports/forecasts_12w.csv", parse_dates=["Date"])

st.subheader("Backtest — mean across 45 stores")
st.dataframe(metrics.groupby("model")[["mape", "wmae"]].mean().round(2), use_container_width=True)

store = st.selectbox("Store", sorted(g.Store.unique()))
sub = g[g.Store == store]
fc = forecasts[forecasts.Store == store]
chart = pd.concat([
    sub.set_index("Date")[["Weekly_Sales"]].rename(columns={"Weekly_Sales": "actual"}),
    fc.set_index("Date")[["sarima", "prophet"]],
])
st.line_chart(chart.tail(80))
st.subheader(f"Store {store} — next 12 weeks")
st.dataframe(fc.round(0), use_container_width=True)
st.metric("Forecast total (Prophet, 12w)", f"${fc.prophet.sum():,.0f}")
st.metric("Forecast total (SARIMA, 12w)", f"${fc.sarima.sum():,.0f}")
