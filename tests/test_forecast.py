import numpy as np
import pandas as pd
from src.forecast import load_store_weekly, mape, wmae, seasonal_naive

def test_load_45_stores():
    g = load_store_weekly()
    assert g.Store.nunique() == 45
    assert (g.Weekly_Sales > 0).all()

def test_mape_perfect():
    assert mape([100, 200], [100, 200]) == 0

def test_wmae_holiday_weight():
    # error 10 on holiday week counts 5x vs error 10 on normal week
    assert wmae([100, 100], [90, 100], [True, False]) > wmae([100, 100], [100, 90], [True, False])

def test_seasonal_naive_length():
    y = np.arange(120, dtype=float)
    assert len(seasonal_naive(y, 12)) == 12
