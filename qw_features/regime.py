"""
Regime detectors. Pure-pandas, no external data dependencies — every
function takes a price (or VIX) Series in and returns a categorical
Series of regime labels of the same length.

Use case from the notebook:

    from qw_features.regime import trend_regime, volatility_regime
    df['trend'] = trend_regime(df['close'])
    df['vol_regime'] = volatility_regime(df['close'])

These Python helpers let notebook research join regime labels onto the
same DataFrame the user is iterating on, without an HTTP roundtrip.
"""
from __future__ import annotations

import pandas as pd
import numpy as np


def vix_regime(vix: pd.Series, *, low: float = 15.0, high: float = 25.0) -> pd.Series:
    """
    Categorize each VIX value as 'calm' (< `low`), 'normal' (`low` ≤ VIX
    < `high`), or 'stress' (≥ `high`). Default thresholds match the
    common-sense buckets in finance literature (VIX < 15 = calm,
    15-25 = normal, > 25 = stressed).

    Returns a categorical Series with the same index as `vix`. NaN VIX
    inputs propagate to NaN labels.
    """
    if low >= high:
        raise ValueError("vix_regime: low must be < high")
    out = pd.Series(pd.NA, index=vix.index, dtype="object")
    v = vix.astype(float)
    out[v < low] = "calm"
    out[(v >= low) & (v < high)] = "normal"
    out[v >= high] = "stress"
    return out.astype("category")


def trend_regime(
    close: pd.Series,
    *,
    fast: int = 50,
    slow: int = 200,
    flat_threshold: float = 0.0,
) -> pd.Series:
    """
    Classic moving-average crossover regime. Returns 'bull' when fast EMA
    > slow EMA, 'bear' when fast < slow, 'flat' when their gap (in close
    units) is within ±flat_threshold.

    Defaults (50/200, threshold=0) reproduce the textbook 50/200 cross
    with a binary bull/bear label. Pass a small positive flat_threshold
    to add a chop band (e.g. `0.01 * close.mean()` for "within 1% of the
    long-run average").
    """
    if fast < 1 or slow < 1:
        raise ValueError("trend_regime: fast/slow must be ≥ 1")
    if fast >= slow:
        raise ValueError("trend_regime: fast must be < slow")
    s = close.astype(float)
    f = s.ewm(span=fast, adjust=False).mean()
    sl = s.ewm(span=slow, adjust=False).mean()
    gap = f - sl
    out = pd.Series(pd.NA, index=close.index, dtype="object")
    out[gap > flat_threshold] = "bull"
    out[gap < -flat_threshold] = "bear"
    out[gap.abs() <= flat_threshold] = "flat"
    return out.astype("category")


def volatility_regime(close: pd.Series, *, window: int = 20, q_low: float = 0.33, q_high: float = 0.67) -> pd.Series:
    """
    Categorize each bar by where its `window`-day realized volatility
    falls in the in-sample distribution. Returns 'low_vol' / 'mid_vol' /
    'high_vol'.

    `q_low`/`q_high` are the quantile cut-offs over the FULL series (not
    rolling) — the regime label is inherently in-sample, so use this for
    descriptive labelling on a backtest result, not as a live signal in
    a forward-trading rule.
    """
    if window < 2:
        raise ValueError("volatility_regime: window must be ≥ 2")
    if not (0 < q_low < q_high < 1):
        raise ValueError("volatility_regime: require 0 < q_low < q_high < 1")
    s = close.astype(float)
    ret = s.pct_change()
    rv = ret.rolling(window).std() * np.sqrt(252)
    lo = rv.quantile(q_low)
    hi = rv.quantile(q_high)
    out = pd.Series(pd.NA, index=close.index, dtype="object")
    out[rv < lo] = "low_vol"
    out[(rv >= lo) & (rv < hi)] = "mid_vol"
    out[rv >= hi] = "high_vol"
    return out.astype("category")


def drawdown_regime(close: pd.Series, *, threshold: float = 0.10) -> pd.Series:
    """
    'in_drawdown' whenever the close is more than `threshold` below its
    rolling all-time high; 'recovered' otherwise. 10% is the conventional
    correction threshold; pass 0.20 for the bear-market definition.
    """
    if threshold <= 0:
        raise ValueError("drawdown_regime: threshold must be > 0")
    s = close.astype(float)
    peak = s.cummax()
    dd = (peak - s) / peak
    out = pd.Series("recovered", index=close.index, dtype="object")
    out[dd > threshold] = "in_drawdown"
    return out.astype("category")
