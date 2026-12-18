"""Synthetic input, OHLC validation, and point-in-time features."""
import numpy as np
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]
FEATURES = ["return_1", "momentum_5", "trend_20", "volatility_10", "range_pct", "open_gap"]


def synthetic(seed=42, n=580):
    """Generate a fictitious instrument with alternating trend regimes."""
    rng = np.random.default_rng(seed)
    regime = np.where(np.arange(n) // 48 % 2 == 0, 0.0028, -0.0024)
    opens = np.empty(n)
    closes = np.empty(n)
    previous = 100.0
    for i in range(n):
        opens[i] = previous * np.exp(rng.normal(0, .003))
        closes[i] = opens[i] * np.exp(regime[i] + rng.normal(0, .008))
        previous = closes[i]
    high = np.maximum(opens, closes) * (1 + rng.uniform(.001, .012, n))
    low = np.minimum(opens, closes) * (1 - rng.uniform(.001, .012, n))
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame(dict(Open=opens, High=high, Low=low, Close=closes), index=idx)


def load_bars(path):
    bars = pd.read_csv(path)
    bars.columns = [str(x).strip().title() for x in bars.columns]
    if "Date" not in bars or any(c not in bars for c in OHLC):
        raise ValueError("CSV needs Date, Open, High, Low, Close.")
    dates = pd.to_datetime(bars.pop("Date"), errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Dates must be unique daily timestamps (without intraday times).")
    if not dates.is_monotonic_increasing:
        raise ValueError("Sort Date ascending before analysis.")
    bars.index = pd.DatetimeIndex(dates)
    bars = bars[OHLC].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(bars.to_numpy()).all() or (bars <= 0).any().any():
        raise ValueError("OHLC values must be positive, finite and complete.")
    if (bars.High < bars[["Open", "Close"]].max(axis=1)).any() or (
        bars.Low > bars[["Open", "Close"]].min(axis=1)
    ).any():
        raise ValueError("High and Low must bound the session's Open and Close.")
    return bars


def make_features(bars):
    close = bars.Close
    returns = close.pct_change()
    return pd.DataFrame({
        "return_1": returns,
        "momentum_5": close.pct_change(5),
        "trend_20": close / close.rolling(20).mean() - 1,
        "volatility_10": returns.rolling(10).std(),
        "range_pct": (bars.High - bars.Low) / close,
        "open_gap": bars.Open / close.shift(1) - 1,
    })
