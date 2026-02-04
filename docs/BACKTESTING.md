# Backtesting Methodology

## Walk-forward protocol

1. Order rows by date.
2. At index i, train on rows [0, i) and test on rows [i, i + step).
3. Slide i forward by `step`; never resample inside a window.
4. Report MAE and RMSE per window; directional accuracy counts a hit when
   the predicted sign equals the realized sign.

## Why not a fixed split

A single 80/20 split lets the model peek at regime structure; financial
series are non-stationary. The expanding-window protocol mirrors the
decision a trader actually faces.
