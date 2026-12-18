"""
Pure-pandas technical features. Importable from notebook cells:

    from qw_features.technical import rsi, atr, zscore
    df['rsi14'] = rsi(df['close'], 14)

All functions accept a pandas Series (or DataFrame for ATR) and return a
Series of the same length, with NaN for the warm-up period. No I/O, no
network, no global state — safe to call inside the RestrictedPython sandbox.
"""
from __future__ import annotations

import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's RSI on a close series.

    First `period` values are the simple-mean seed; subsequent values use
    Wilder's smoothing (alpha = 1 / period). Matches the convention used by
    `ta.momentum.RSIIndicator` and TradingView's built-in RSI.
    """
    if period < 2:
        raise ValueError("rsi period must be at least 2")
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, pd.NA)
    out = 100.0 - 100.0 / (1.0 + rs)
    # When avg_loss is 0, rs is NA → out is NA. Replace with 100 (canonical).
    return out.fillna(100.0).where(close.notna())


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range. Wilder's smoothing again. Returns a Series of the
    same length as the inputs; first `period - 1` values are NaN.
    """
    if period < 2:
        raise ValueError("atr period must be at least 2")
    prev_close = close.astype(float).shift(1)
    high = high.astype(float)
    low = low.astype(float)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling z-score (mean-and-stdev normalized) over `window` bars. Returns
    NaN until `window` bars are available. Useful for "is the latest bar
    unusually large?" features without baking in a hard threshold.
    """
    if window < 2:
        raise ValueError("zscore window must be at least 2")
    s = series.astype(float)
    rolling_mean = s.rolling(window).mean()
    rolling_std = s.rolling(window).std()
    return (s - rolling_mean) / rolling_std.replace(0.0, pd.NA)


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average. NaN for the first `window-1` bars."""
    if window < 1:
        raise ValueError("sma window must be at least 1")
    return series.astype(float).rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """
    Exponential moving average using pandas' ewm with span (so alpha = 2 /
    (span + 1)). Matches the convention used in TradingView and most
    charting libraries. The first `span - 1` bars have weak smoothing —
    use min_periods=span to require a full warmup if exact matches matter.
    """
    if span < 1:
        raise ValueError("ema span must be at least 1")
    return series.astype(float).ewm(span=span, adjust=False).mean()


def bollinger_bands(series: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """
    Bollinger Bands (mean, upper, lower) over `window` bars at `n_std`
    standard deviations. Returns a 3-column DataFrame so a single call
    populates everything: `bb = bollinger_bands(close); df['bb_upper']
    = bb['upper']`.
    """
    if window < 2:
        raise ValueError("bollinger window must be at least 2")
    s = series.astype(float)
    mid = s.rolling(window).mean()
    sd = s.rolling(window).std()
    return pd.DataFrame(
        {
            "mid": mid,
            "upper": mid + n_std * sd,
            "lower": mid - n_std * sd,
        }
    )


def volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    """
    Liquidity-spike feature: rolling z-score of volume. Same math as
    zscore() but the explicit name makes intent clear in research code
    (`df['vol_z'] = volume_zscore(df['volume'])`).
    """
    return zscore(volume, window)


def pct_rank(series: pd.Series, window: int = 252) -> pd.Series:
    """
    Rolling percentile rank (0..1) of the latest value within the trailing
    `window` bars. Used for relative-strength features that are robust to
    distribution shifts ("today's RSI is in the 95th percentile of the
    past year of RSIs").
    """
    if window < 2:
        raise ValueError("pct_rank window must be at least 2")
    s = series.astype(float)
    return s.rolling(window).apply(
        lambda w: (w < w.iloc[-1]).sum() / max(1, len(w) - 1),
        raw=False,
    )


def session_flag(timestamps: pd.Series, *, start: str = "09:30", end: str = "16:00") -> pd.Series:
    """
    Boolean Series marking bars whose timestamp falls inside the regular
    cash session (default US RTH 09:30–16:00). Useful for filtering out
    overnight gaps in 1-min backtests.

    `timestamps` must be a datetime-like Series. The `start`/`end` strings
    are HH:MM in the same timezone as the timestamps.
    """
    ts = pd.to_datetime(timestamps, errors="coerce")
    minutes = ts.dt.hour * 60 + ts.dt.minute
    s_h, s_m = (int(x) for x in start.split(":"))
    e_h, e_m = (int(x) for x in end.split(":"))
    s_min = s_h * 60 + s_m
    e_min = e_h * 60 + e_m
    return (minutes >= s_min) & (minutes < e_min)
