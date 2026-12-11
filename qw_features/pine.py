"""
TradingView Pine Script built-ins, computed the way Pine computes them.

A pasted Pine strategy is translated into a backtesting.py Strategy, and the
translation calls these instead of re-deriving each indicator. The formulas
differ from the usual pandas idioms in ways that move signals:

- `ta.ema` and `ta.rma` are SEEDED with the simple mean of their first
  `length` values; `Series.ewm(adjust=False)` seeds with the first value.
- `ta.rsi` and `ta.atr` smooth with `ta.rma` (Wilder), seeded the same way.
- `ta.stdev` is the POPULATION deviation by default; `rolling().std()` is the
  sample deviation.
- `ta.supertrend` ratchets its bands: a band only moves against the trend
  when the previous close crossed it. A band recomputed fresh on every bar
  flips far less often.
- `ta.crossover(a, b)` is `a > b and a[1] <= b[1]`; backtesting.py's
  `crossover` needs `a[1] < b[1]`.

Every function takes array-likes (numpy arrays, pandas Series, backtesting.py
`_Array`s) and returns float numpy arrays of the same length, NaN where Pine
returns `na`. No I/O and no state: safe inside the sandbox.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _seeded(src, length: int, alpha: float) -> np.ndarray:
    """Pine's recursive average: the first value is the simple mean of the
    first `length` valid values, then `alpha * src + (1 - alpha) * prev`."""
    x = _f(src)
    n = len(x)
    out = np.full(n, np.nan)
    length = int(length)
    if length < 1 or n == 0:
        return out
    valid = ~np.isnan(x)
    run = 0
    seed_at = -1
    for i in range(n):
        run = run + 1 if valid[i] else 0
        if run >= length:
            seed_at = i
            break
    if seed_at < 0:
        return out
    prev = float(np.mean(x[seed_at - length + 1: seed_at + 1]))
    out[seed_at] = prev
    for i in range(seed_at + 1, n):
        v = x[i]
        if np.isnan(v):
            # Pine: na input makes the average na, and the next valid bar
            # re-seeds from a fresh simple mean.
            out[i] = np.nan
            prev = np.nan
            continue
        if np.isnan(prev):
            window = x[max(0, i - length + 1): i + 1]
            if len(window) == length and not np.isnan(window).any():
                prev = float(np.mean(window))
                out[i] = prev
            continue
        prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def sma(src, length: int) -> np.ndarray:
    """ta.sma — mean of the last `length` values; na until there are that many."""
    return pd.Series(_f(src)).rolling(int(length), min_periods=int(length)).mean().to_numpy()


def ema(src, length: int) -> np.ndarray:
    """ta.ema — alpha 2/(length+1), seeded with ta.sma of the first `length` values."""
    return _seeded(src, length, 2.0 / (int(length) + 1.0))


def rma(src, length: int) -> np.ndarray:
    """ta.rma (Wilder) — alpha 1/length, seeded with ta.sma of the first `length` values."""
    return _seeded(src, length, 1.0 / int(length))


def wma(src, length: int) -> np.ndarray:
    """ta.wma — linearly weighted, the newest value weighted `length`."""
    length = int(length)
    x = _f(src)
    out = np.full(len(x), np.nan)
    if length < 1 or len(x) < length:
        return out
    w = np.arange(1, length + 1, dtype=float)
    out[length - 1:] = np.convolve(x, w[::-1], mode="valid") / w.sum()
    return out


def vwma(src, volume, length: int) -> np.ndarray:
    """ta.vwma — sma(src * volume) / sma(volume)."""
    s, v = _f(src), _f(volume)
    return sma(s * v, length) / sma(v, length)


def change(src, length: int = 1) -> np.ndarray:
    """ta.change — src - src[length]."""
    s = pd.Series(_f(src))
    return (s - s.shift(int(length))).to_numpy()


def mom(src, length: int) -> np.ndarray:
    """ta.mom — src - src[length]."""
    return change(src, length)


def roc(src, length: int) -> np.ndarray:
    """ta.roc — 100 * (src - src[length]) / src[length]."""
    s = pd.Series(_f(src))
    prev = s.shift(int(length))
    return (100.0 * (s - prev) / prev).to_numpy()


def highest(src, length: int) -> np.ndarray:
    """ta.highest(src, length) — the highest value of the last `length` bars, this one included."""
    return pd.Series(_f(src)).rolling(int(length), min_periods=int(length)).max().to_numpy()


def lowest(src, length: int) -> np.ndarray:
    """ta.lowest(src, length) — the lowest value of the last `length` bars, this one included."""
    return pd.Series(_f(src)).rolling(int(length), min_periods=int(length)).min().to_numpy()


def stdev(src, length: int, biased: bool = True) -> np.ndarray:
    """ta.stdev — the POPULATION deviation unless biased=False."""
    return pd.Series(_f(src)).rolling(int(length), min_periods=int(length)).std(ddof=0 if biased else 1).to_numpy()


def dev(src, length: int) -> np.ndarray:
    """ta.dev — mean absolute deviation from the ta.sma."""
    length = int(length)
    return pd.Series(_f(src)).rolling(length, min_periods=length).apply(lambda a: float(np.mean(np.abs(a - a.mean()))), raw=True).to_numpy()


def tr(high, low, close, handle_na: bool = True) -> np.ndarray:
    """ta.tr — true range. On the first bar (no previous close) it is high - low
    when handle_na is true (as ta.atr uses it), na otherwise."""
    h, l, c = _f(high), _f(low), _f(close)
    pc = np.concatenate([[np.nan], c[:-1]])
    out = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    if len(out):
        out[0] = (h[0] - l[0]) if handle_na else np.nan
    return out


def atr(high, low, close, length: int) -> np.ndarray:
    """ta.atr — ta.rma of the true range."""
    return rma(tr(high, low, close, True), length)


def rsi(src, length: int) -> np.ndarray:
    """ta.rsi — Wilder's RSI with ta.rma, 100 when there were no losses and 0 when no gains."""
    ch = change(src, 1)
    up = rma(np.where(np.isnan(ch), np.nan, np.maximum(ch, 0.0)), length)
    down = rma(np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0.0)), length)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(down == 0, 100.0, np.where(up == 0, 0.0, 100.0 - 100.0 / (1.0 + up / down)))
    out[np.isnan(up) | np.isnan(down)] = np.nan
    return out


def macd(src, fast_length: int, slow_length: int, signal_length: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ta.macd — [macd, signal, histogram]: ema(fast) - ema(slow), its ema, and their difference."""
    line = ema(src, fast_length) - ema(src, slow_length)
    signal = ema(line, signal_length)
    return line, signal, line - signal


def bb(src, length: int, mult: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ta.bb — [basis, upper, lower]: ta.sma and mult × the population ta.stdev."""
    basis = sma(src, length)
    d = mult * stdev(src, length)
    return basis, basis + d, basis - d


def stoch(source, high, low, length: int) -> np.ndarray:
    """ta.stoch — 100 * (source - lowest(low)) / (highest(high) - lowest(low))."""
    lo, hi = lowest(low, length), highest(high, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100.0 * (_f(source) - lo) / (hi - lo)


def cci(src, length: int) -> np.ndarray:
    """ta.cci — (src - sma) / (0.015 * dev)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (_f(src) - sma(src, length)) / (0.015 * dev(src, length))


def dmi(high, low, close, di_length: int, adx_smoothing: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ta.dmi — [+DI, -DI, ADX], each smoothed with ta.rma."""
    h, l = _f(high), _f(low)
    up = change(h, 1)
    down = -change(l, 1)
    plus_dm = np.where(np.isnan(up), np.nan, np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = np.where(np.isnan(down), np.nan, np.where((down > up) & (down > 0), down, 0.0))
    # `ta.tr` with no argument is ta.tr(false): na on the first bar.
    trur = rma(tr(high, low, close, False), di_length)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = _fixnan(100.0 * rma(plus_dm, di_length) / trur)
        minus = _fixnan(100.0 * rma(minus_dm, di_length) / trur)
        s = plus + minus
        dx = 100.0 * np.abs(plus - minus) / np.where(s == 0, 1.0, s)
    return plus, minus, rma(dx, adx_smoothing)


def _fixnan(x) -> np.ndarray:
    """Pine's fixnan: a na value is replaced by the last value that was not na."""
    return pd.Series(_f(x)).ffill().to_numpy()


def supertrend(high, low, close, factor: float, atr_period: int) -> Tuple[np.ndarray, np.ndarray]:
    """ta.supertrend(factor, atrPeriod) — [supertrend, direction]. direction is
    -1 in an UPTREND and +1 in a downtrend, exactly as Pine returns it, so a
    flip up is the bar where direction changes from 1 to -1."""
    h, l, c = _f(high), _f(low), _f(close)
    n = len(c)
    a = atr(h, l, c, atr_period)
    src = (h + l) / 2.0
    upper = src + factor * a
    lower = src - factor * a
    st = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    prev_upper = np.nan
    prev_lower = np.nan
    prev_st = np.nan
    for i in range(n):
        pl = 0.0 if np.isnan(prev_lower) else prev_lower
        pu = 0.0 if np.isnan(prev_upper) else prev_upper
        pc = c[i - 1] if i > 0 else np.nan
        lo, up = lower[i], upper[i]
        if not np.isnan(lo):
            lo = lo if (lo > pl or (not np.isnan(pc) and pc < pl)) else pl
        if not np.isnan(up):
            up = up if (up < pu or (not np.isnan(pc) and pc > pu)) else pu
        if i == 0 or np.isnan(a[i - 1]):
            d = 1.0
        elif prev_st == prev_upper:
            d = -1.0 if c[i] > up else 1.0
        else:
            d = 1.0 if c[i] < lo else -1.0
        s = lo if d == -1.0 else up
        direction[i] = d
        st[i] = s
        prev_upper, prev_lower, prev_st = up, lo, s
    # No direction before the ATR exists (as PineTS reports it), so the first
    # `ta.change(direction)` is na rather than a flip out of nothing.
    direction[np.isnan(a)] = np.nan
    return st, direction


def crossover(a, b) -> np.ndarray:
    """ta.crossover — a > b on this bar and a <= b on the previous one (1.0 / 0.0)."""
    x, y = _f(a), np.broadcast_to(_f(b), np.shape(_f(a))).astype(float)
    px = np.concatenate([[np.nan], x[:-1]])
    py = np.concatenate([[np.nan], y[:-1]])
    with np.errstate(invalid="ignore"):
        return ((x > y) & (px <= py)).astype(float)


def crossunder(a, b) -> np.ndarray:
    """ta.crossunder — a < b on this bar and a >= b on the previous one (1.0 / 0.0)."""
    x, y = _f(a), np.broadcast_to(_f(b), np.shape(_f(a))).astype(float)
    px = np.concatenate([[np.nan], x[:-1]])
    py = np.concatenate([[np.nan], y[:-1]])
    with np.errstate(invalid="ignore"):
        return ((x < y) & (px >= py)).astype(float)


def cross(a, b) -> np.ndarray:
    """ta.cross — either a crossover or a crossunder (1.0 / 0.0)."""
    return np.maximum(crossover(a, b), crossunder(a, b))


def barssince(condition) -> np.ndarray:
    """ta.barssince — bars since the condition was last true (0 on a true bar), na before the first."""
    cond = _f(condition)
    out = np.full(len(cond), np.nan)
    last = -1
    for i, v in enumerate(cond):
        if not np.isnan(v) and v != 0:
            last = i
        if last >= 0:
            out[i] = i - last
    return out


def valuewhen(condition, source, occurrence: int = 0) -> np.ndarray:
    """ta.valuewhen — the source value on the `occurrence`-th most recent bar the condition was true."""
    cond, src = _f(condition), _f(source)
    out = np.full(len(cond), np.nan)
    hits: list = []
    for i in range(len(cond)):
        if not np.isnan(cond[i]) and cond[i] != 0:
            hits.append(src[i])
        if len(hits) > occurrence:
            out[i] = hits[-1 - int(occurrence)]
    return out
