"""DA-5 Retail Sales Forecasting: SARIMA vs Prophet, 12-week forecasts for 45 Walmart stores."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HORIZON = 12

def load_store_weekly(path="data/train.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    g = (df.groupby(["Store", "Date"], as_index=False)
           .agg(Weekly_Sales=("Weekly_Sales", "sum"),
                IsHoliday=("IsHoliday", lambda s: (s.astype(str).str.upper() == "TRUE").any())))
    return g.sort_values(["Store", "Date"])

def wmae(actual, pred, is_holiday):
    w = np.where(is_holiday, 5.0, 1.0)
    return float(np.sum(w * np.abs(np.asarray(actual) - np.asarray(pred))) / np.sum(w))

def mape(actual, pred):
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs((actual - np.asarray(pred)) / actual)) * 100)

def sarima_forecast(y, horizon=HORIZON):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    model = SARIMAX(y, order=(2, 1, 0), seasonal_order=(1, 0, 0, 52),
                    enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False, maxiter=50)
    return np.asarray(res.forecast(horizon))

def prophet_forecast(dates, y, horizon=HORIZON):
    from prophet import Prophet
    df = pd.DataFrame({"ds": dates, "y": y})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, interval_width=0.8, uncertainty_samples=100)
    m.fit(df)
    future = m.make_future_dataframe(periods=horizon, freq="W-FRI")
    fc = m.predict(future)
    return fc.tail(horizon)["yhat"].to_numpy(), fc.tail(horizon)["yhat_lower"].to_numpy(), fc.tail(horizon)["yhat_upper"].to_numpy()

def seasonal_naive(y, horizon=HORIZON, season=52):
    y = np.asarray(y)
    return np.array([y[-season + (i % season)] for i in range(horizon)])

def backtest_store(sub, horizon=HORIZON):
    train, test = sub.iloc[:-horizon], sub.iloc[-horizon:]
    out = {}
    out["naive"] = seasonal_naive(train.Weekly_Sales.to_numpy(), horizon)
    out["sarima"] = sarima_forecast(train.Weekly_Sales.to_numpy(), horizon)
    out["prophet"] = prophet_forecast(train.Date, train.Weekly_Sales.to_numpy(), horizon)[0]
    rows = []
    for name, pred in out.items():
        rows.append({"model": name, "mape": mape(test.Weekly_Sales, pred),
                     "wmae": wmae(test.Weekly_Sales, pred, test.IsHoliday.to_numpy())})
    return rows

def forecast_store(sub, horizon=HORIZON):
    dates = pd.date_range(sub.Date.max() + pd.Timedelta(weeks=1), periods=horizon, freq="W-FRI")
    sar = sarima_forecast(sub.Weekly_Sales.to_numpy(), horizon)
    pro, lo, hi = prophet_forecast(sub.Date, sub.Weekly_Sales.to_numpy(), horizon)
    return pd.DataFrame({"Store": sub.Store.iloc[0], "Date": dates,
                         "sarima": sar, "prophet": pro, "prophet_lower": lo, "prophet_upper": hi})
