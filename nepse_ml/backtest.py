# Walk-forward validation: no look-ahead, expanding train window.

from .features import add_features
from .models import LinearRegression


def build_xy(rows, horizon=1):
    # X = feature rows with a full window; y = forward return over `horizon` days.
    feats = add_features([r["close"] for r in rows])
    closes = [r["close"] for r in rows]
    X, y = [], []
    for i in range(len(rows) - horizon):
        f = feats[i]
        if all(v is not None for v in f.values()):
            X.append(list(f.values()))
            y.append((closes[i + horizon] - closes[i]) / closes[i])
    return X, y


def walk_forward(rows, train_min=120, step=5, horizon=1):
    X, y = build_xy(rows, horizon)
    results = []
    i = train_min
    while i + step <= len(X):
        train_X, train_y = X[:i], y[:i]
        test_X, test_y = X[i:i + step], y[i:i + step]
        model = LinearRegression().fit(train_X, train_y)
        errors = [model.predict(x) - actual for x, actual in zip(test_X, test_y)]
        mae = sum(abs(e) for e in errors) / len(errors)
        rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
        results.append({"test_end_index": i + step, "mae": round(mae, 6), "rmse": round(rmse, 6)})
        i += step
    return results


def directional_accuracy(rows, horizon=1, train_min=120):
    X, y = build_xy(rows, horizon)
    if len(X) < train_min + 5:
        return []
    hits, total = 0, 0
    for i in range(train_min, len(X) - 1):
        model = LinearRegression().fit(X[:i], y[:i])
        pred = model.predict(X[i])
        if (pred > 0) == (y[i] > 0):
            hits += 1
        total += 1
    return [round(hits / total, 4)] if total else []
