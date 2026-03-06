import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nepse_ml.features import sma, rsi, volatility
from nepse_ml.models import LinearRegression, LogisticModel
from nepse_ml.backtest import build_xy


def test_sma_basic():
    assert sma([1, 2, 3, 4, 5], 5) == [3.0]
    assert sma([1, 2, 3], 5) == []


def test_rsi_bounds_and_extremes():
    rising = [i * 1.0 for i in range(30)]
    scores = rsi(rising, 14)
    assert all(s == 100.0 for s in scores)
    assert 0 <= rsi([5, 5, 5, 5, 5] * 6, 14)[0] <= 100


def test_linear_regression_fits_line():
    X = [[i] for i in range(20)]
    y = [3 * i + 2 for i in range(20)]
    model = LinearRegression().fit(X, y)
    assert abs(model.predict([10]) - 32) < 1e-6


def test_logistic_separates():
    X = [[0], [1], [2], [3]] + [[10], [11], [12], [13]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    m = LogisticModel(epochs=500).fit(X, y)
    assert m.predict([1]) == 0 and m.predict([12]) == 1


def test_walk_forward_xy_alignment():
    rows = [{"close": 100 + i, "date": None} for i in range(200)]
    X, y = build_xy(rows, horizon=1)
    assert len(X) == len(y) == 180  # 200 minus window burn-in of 20
