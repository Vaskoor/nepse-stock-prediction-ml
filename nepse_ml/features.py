# Technical features computed from closes only — no pandas required.

import math


def sma(closes, n):
    if len(closes) < n:
        return []
    out = []
    for i in range(n - 1, len(closes)):
        out.append(sum(closes[i - n + 1:i + 1]) / n)
    return out


def rsi(closes, period=14):
    if len(closes) <= period:
        return []
    gains, losses = [], []
    for i in range(1, len(closes)):
        change = closes[i] - closes[i - 1]
        gains.append(max(0.0, change))
        losses.append(max(0.0, -change))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out = []
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            out.append(100.0)
        else:
            rs = avg_gain / avg_loss
            out.append(100 - 100 / (1 + rs))
    return out


def volatility(closes, n=20):
    if len(closes) < n + 1:
        return []
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    out = []
    for i in range(n - 1, len(rets)):
        window = rets[i - n + 1:i + 1]
        mean = sum(window) / n
        var = sum((x - mean) ** 2 for x in window) / (n - 1)
        out.append(math.sqrt(var))
    return out


def add_features(closes):
    # Assemble an aligned feature matrix; shorter series pad the head with None.
    n = len(closes)
    s5 = sma(closes, 5)
    s20 = sma(closes, 20)
    r = rsi(closes, 14)
    v = volatility(closes, 20)
    rows = []
    for i in range(n):
        rows.append({
            "sma5": s5[i - 4] if i >= 4 else None,
            "sma20": s20[i - 19] if i >= 19 else None,
            "rsi14": r[i - 13] if i >= 13 else None,
            "vol20": v[i - 19] if i >= 19 else None,
        })
    return rows
