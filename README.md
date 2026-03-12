# NEPSE Stock Prediction ML

A dependency-light machine-learning toolkit for Nepal Stock Exchange daily
data: feature engineering, models and honest walk-forward validation in pure
Python. The Streamlit demo (`app.py`) consumes the same package.

## Package

- `nepse_ml/data.py` — CSV loader tolerant of NEPSE holiday placeholders
- `nepse_ml/features.py` — SMA, RSI (Wilder smoothing) and log volatility
- `nepse_ml/models.py` — ridge linear regression via normal equations and a
  gradient-descent logistic direction classifier
- `nepse_ml/backtest.py` — expanding-window walk-forward with no look-ahead,
  MAE/RMSE reports and directional accuracy
- `nepse_ml/cli.py` — report generation from any daily CSV

## Why walk-forward

Fixed train/test splits leak information on financial series. The backtester
trains on everything before index i and tests the next `step` rows, so every
reported metric reflects decisions made without future knowledge.

## Running

```bash
python -m nepse_ml.cli SANIMA_cleanedlatest.csv --step 5
python app.py   # streamlit demo
```

## Tests

```bash
python -m pytest tests -q
```

## License

MIT — see [LICENSE](LICENSE).
