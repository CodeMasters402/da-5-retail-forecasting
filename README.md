# DA-5 · Retail Sales Forecasting

Twelve-week sales forecasts for all 45 Walmart stores, comparing SARIMA and Prophet
against a seasonal-naive baseline.

![Dashboard](assets/dashboard.png)

## Business problem
Retail planners need store-level weekly forecasts for staffing, inventory and
promotions — especially around holidays, when errors cost most. This project
forecasts weekly sales per store and scores models with holiday weeks weighted 5x
(WMAE, the original Walmart competition metric).

## Data
Walmart Store Sales Forecasting (Kaggle `aslanahmedov/walmart-sales-forecast`):
421,570 department-week rows, 45 stores, Feb 2010 – Oct 2012, aggregated to
store-week level (6,435 rows, 143 weeks per store).

## Method
- Backtest: last 12 weeks held out per store; seasonal-naive, SARIMA(2,1,0)(1,0,0,52)
  and Prophet (yearly seasonality) scored on MAPE and holiday-weighted WMAE.
- Final: both models refit on full history, 12-week forecasts per store
  (`reports/forecasts_12w.csv`, 540 rows).
- Streamlit dashboard: backtest table, per-store actual vs forecast chart, forecast totals.

## Results
Mean backtest across 45 stores (last 12 weeks held out):
SARIMA MAPE 3.51%, WMAE $38,863 · Prophet MAPE 4.40%, WMAE $46,395 ·
seasonal-naive MAPE 5.46%, WMAE $56,385. SARIMA won 25 stores, Prophet 15, naive 5.

## Run
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/kaggle datasets download -d aslanahmedov/walmart-sales-forecast -p data --unzip
.venv/bin/python run_pipeline.py
.venv/bin/streamlit run app.py
.venv/bin/python -m pytest tests -q
```

## What I would improve next
- Department-level models with holiday/promotion regressors (features.csv markdowns).
- Gradient-boosting global model across stores; forecast reconciliation.
- Prediction intervals for SARIMA; automated retraining schedule.
