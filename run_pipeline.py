import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.forecast import load_store_weekly, backtest_store, forecast_store

def work(args):
    store, sub = args
    bt = pd.DataFrame(backtest_store(sub)); bt["Store"] = store
    fc = forecast_store(sub)
    bt.to_csv(f"reports/metrics_store_{store}.csv", index=False)
    fc.to_csv(f"reports/forecast_store_{store}.csv", index=False)
    return store

if __name__ == "__main__":
    g = load_store_weekly()
    groups = [(s, sub) for s, sub in g.groupby("Store")
              if not os.path.exists(f"reports/forecast_store_{s}.csv")]
    print(f"{len(groups)} stores to run", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for fut in as_completed([ex.submit(work, a) for a in groups]):
            print(f"store {fut.result()} done", flush=True)
    metrics = pd.concat([pd.read_csv(f"reports/metrics_store_{s}.csv") for s in range(1, 46)])
    forecasts = pd.concat([pd.read_csv(f"reports/forecast_store_{s}.csv") for s in range(1, 46)])
    metrics.to_csv("reports/backtest_metrics.csv", index=False)
    forecasts.to_csv("reports/forecasts_12w.csv", index=False)
    print(metrics.groupby("model")[["mape", "wmae"]].mean())
    print("forecast rows", len(forecasts), "stores", forecasts.Store.nunique())
