Built DA-5: retail sales forecasting for all 45 Walmart stores.

I aggregated 421,570 department-week rows to store level, then backtested three approaches on the last 12 weeks of each store: seasonal-naive, SARIMA and Prophet — scored with MAPE and holiday-weighted WMAE (holiday weeks count 5x, when forecast errors cost most).

Result: SARIMA won with 3.51% MAPE vs Prophet 4.40% and naive 5.46%, taking 25 of 45 stores. Both models were then refit on full history to produce 12-week forecasts for every store, shown in a Streamlit dashboard with per-store charts and forecast totals.

Lesson: the classic model beat the modern one here — with only 143 weeks per store, a parsimonious seasonal SARIMA generalised better than Prophet's flexible trend.

#DataAnalytics #Forecasting #Python #TimeSeries
