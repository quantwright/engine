"""
ICT ("Inner Circle Trader" / "smart money") feature primitives. Pure
pandas/numpy, no I/O, no network, no global state — safe to call inside
the RestrictedPython sandbox and from a `backtesting.py` `Strategy.init()`
via `self.I(...)`.

    from qw_features.ict import fair_value_gaps, order_blocks, in_killzone
    fvg = fair_value_gaps(df)
    df['fvg_bull'] = fvg['bull']

Every function takes a pandas DataFrame with columns
`Open, High, Low, Close, Volume` and a DatetimeIndex (the shape
`backtesting.py` uses), or individual Series, and returns Series/DataFrames
aligned to the input length, with NaN/False for the warm-up period.

IMPORTANT — no canonical definitions. ICT concepts are discretionary and
have NO single agreed-upon mathematical definition. Each function below
documents the *precise* rule it implements so a strategy author knows
exactly what they get. Treat these as one reasonable formalisation, not
"the" definition.

IMPORTANT — no look-ahead bias. Every value at bar `i` uses only data from
bars `<= i`. A 3-candle pattern (FVG, displacement) is therefore only
*confirmed* on the closing bar of the pattern (the 3rd candle) — never
back-dated onto the earlier candles. This is required for backtest
validity: a `self.I(...)` array is indexed by the current bar, so a True
at bar `i` means "known as of the close of bar `i`".
"""
from __future__ import annotations

# Underscored on purpose: a strategy imports names from this module, and the
# sandbox refuses underscored names — no module object is exposed through it.
from contextvars import ContextVar as _ContextVar

import numpy as np
import pandas as pd


# ─── internal helpers ──────────────────────────────────────────────────────

def _ohlc(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Extract Open/High/Low/Close as float Series. Raises on missing cols."""
    missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
    if missing:
        raise ValueError(f"ict: DataFrame is missing columns {missing}")
    return (
        df["Open"].astype(float),
        df["High"].astype(float),
        df["Low"].astype(float),
        df["Close"].astype(float),
    )


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's ATR — same definition as `qw_features.technical.atr`, inlined
    here so `ict` has no intra-package import. First `period-1` bars NaN.
    """
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _first_reach(values: np.ndarray, start: int, level: float, below: bool) -> int:
    """
    First index `j >= start` with `values[j] <= level` (`below`) or
    `values[j] >= level`, else -1. Scanned forward in growing numpy chunks, so a
    zone entered within a few bars costs a few comparisons and one never
    entered costs one vectorised pass, not a Python loop over the rest of the
    data.
    """
    n = len(values)
    if not np.isfinite(level):
        return -1
    j = start
    step = 64
    while j < n:
        seg = values[j:j + step]
        hit = np.flatnonzero(seg <= level if below else seg >= level)
        if hit.size:
            return j + int(hit[0])
        j += step
        step = min(step * 4, 1 << 16)
    return -1


# ─── swing structure ───────────────────────────────────────────────────────

def swing_points(high, low=None, lookback: int = 2) -> pd.DataFrame:
    """
    Fractal swing highs and swing lows.

    Definition: a swing high is a bar whose High is strictly greater than the
    Highs of the `lookback` bars on each side of it (default 2, a 5-bar
    fractal); a swing low is a bar whose Low is strictly less than the Lows of
    the `lookback` bars on each side. Equal highs or lows are not a swing. A
    swing is CONFIRMED only once the `lookback` bars after it have closed, so
    `is_swing_high` / `is_swing_low` and the pivot's price (`swing_high_price` /
    `swing_low_price`) are reported on that confirmation bar, `lookback` bars
    after the pivot — never on the pivot bar itself.

    Accepts EITHER a DataFrame — ``swing_points(df)`` — or the two Series
    ``swing_points(df['High'], df['Low'])``. The DataFrame form exists because
    every other detector in this module takes ``df`` first, and this one taking
    two Series made it the only member of the family that could not be handed to
    ``qw_features.mtf.htf_feature``:

        htf_feature(df, '1h', market_structure, lookback=2)   # fine
        htf_feature(df, '1h', swing_points, lookback=2)       # TypeError

    ``htf_feature`` calls ``feature_fn(htf_df, **kwargs)`` and its own docstring
    promises "exactly the shape of the qw_features.ict detectors" — which this
    function was not. Measured 2026-08-30: a generated strategy wrote precisely
    that call, matching the documented pattern, and died with
    ``swing_points() missing 1 required positional argument: 'low'``. The trap
    was the API's, not the model's, so the API is what changed.

    Rule: bar `i` is a **swing high** if `high[i]` is strictly greater than
    the highs of all `lookback` bars on each side; a **swing low** if
    `low[i]` is strictly less than the lows of all `lookback` bars on each
    side. With the default `lookback=2` this is the classic 5-bar fractal.

    NO LOOK-AHEAD CAVEAT: a swing point at bar `i` can only be *confirmed*
    once `lookback` bars to its right have closed. The returned booleans are
    therefore positioned on the confirmation bar `i + lookback` (the bar at
    which the pattern becomes known), NOT on the pivot bar `i`. The pivot's
    own price level is given in the `*_price` / `*_at` columns so a strategy
    can reference where the swing actually sits.

    Returns a DataFrame aligned to the input with columns:
        is_swing_high  bool   True on the confirmation bar of a swing high
        is_swing_low   bool   True on the confirmation bar of a swing low
        swing_high_price float  the pivot high level (NaN where no swing)
        swing_low_price  float  the pivot low level  (NaN where no swing)

    First `2 * lookback` bars are False / NaN (warm-up).
    """
    if lookback < 1:
        raise ValueError("swing_points: lookback must be >= 1")
    if low is None:
        # DataFrame form. Deliberately strict about the columns rather than
        # guessing: a silently wrong column here would produce swings from the
        # wrong series and nothing downstream could tell.
        if not isinstance(high, pd.DataFrame):
            raise TypeError(
                "swing_points: pass a DataFrame with High/Low columns, or both "
                "the high and low Series"
            )
        frame = high
        missing = [c for c in ("High", "Low") if c not in frame.columns]
        if missing:
            raise KeyError(f"swing_points: DataFrame is missing {missing}")
        high, low = frame["High"], frame["Low"]
    high = high.astype(float)
    low = low.astype(float)
    n = len(high)
    span = 2 * lookback + 1

    # Centered rolling max/min: pivot is a swing iff it equals the window
    # extremum AND is strictly beyond every neighbour.
    win_max = high.rolling(span, center=True).max()
    win_min = low.rolling(span, center=True).min()
    is_pivot_high = (high == win_max)
    is_pivot_low = (low == win_min)
    # Enforce *strict* — a flat-topped double bar is not a clean swing.
    for k in range(1, lookback + 1):
        is_pivot_high &= (high > high.shift(k)) & (high > high.shift(-k))
        is_pivot_low &= (low < low.shift(k)) & (low < low.shift(-k))
    is_pivot_high = is_pivot_high.fillna(False)
    is_pivot_low = is_pivot_low.fillna(False)

    # Shift detection forward by `lookback` so True lands on the confirmation
    # bar (no look-ahead). The pivot price is carried along.
    is_swing_high = is_pivot_high.shift(lookback, fill_value=False)
    is_swing_low = is_pivot_low.shift(lookback, fill_value=False)
    swing_high_price = high.where(is_pivot_high).shift(lookback)
    swing_low_price = low.where(is_pivot_low).shift(lookback)

    return pd.DataFrame(
        {
            "is_swing_high": is_swing_high,
            "is_swing_low": is_swing_low,
            "swing_high_price": swing_high_price,
            "swing_low_price": swing_low_price,
        },
        index=high.index,
    )


# ─── fair value gaps ───────────────────────────────────────────────────────

def fair_value_gaps(df: pd.DataFrame, displacement_period: int = 10) -> pd.DataFrame:
    """
    Fair Value Gaps (FVG) — the 3-candle imbalance.

    Definition: three consecutive candles, flagged on candle 3 (bar i). A
    bullish gap is candle 1's High (bar i-2) below candle 3's Low; it runs from
    candle 1's High (`gap_bottom`) up to candle 3's Low (`gap_top`). A bearish
    gap is candle 1's Low above candle 3's High; it runs from candle 3's High
    (`gap_bottom`) up to candle 1's Low (`gap_top`). There is no minimum size.
    The DISPLACEMENT candle is candle 2 (bar i-1), not the flag bar: on the
    flag bar `disp_body` is candle 2's |Close - Open|, `disp_range` its
    High - Low, and `disp_body_ratio` its body divided by the mean body of the
    `displacement_period` candles before candle 2 (default 10), while
    `Close[-1] - Open[-1]` there is candle 3's body. `fvg_active` stays True
    from the flag bar until the first later bar that trades back into the gap
    (a Low at or below `gap_top` for a bullish gap, a High at or above
    `gap_bottom` for a bearish one).

    Rule (gap measured between candle `i-2` and candle `i`, displacement
    candle is `i-1`):
        bullish FVG  when  High[i-2] < Low[i]   → gap = (Low[i], High[i-2])
        bearish FVG  when  Low[i-2]  > High[i]  → gap = (Low[i-2], High[i])
    The FVG is *confirmed and reported on bar `i`* (the 3rd candle) — never
    back-dated onto `i-2`/`i-1`. No look-ahead.

    THE DISPLACEMENT CANDLE IS `i-1`, NOT THE FLAG BAR. On the bar where
    `bull`/`bear` is True, `self.data.Close[-1] - self.data.Open[-1]` is candle
    3's body — the candle after the move. ROUND 81 (P5) tested "displacement"
    exactly that way and took 12 trades where reading candle 2 gives 53. So the
    displacement candle's own measures ride on the flag bar (0.0 on every other
    bar, so a threshold test is False there; NaN only while the average warms up):
        disp_body        |Close - Open| of candle `i-1`
        disp_range       High - Low of candle `i-1`
        disp_body_ratio  disp_body / mean body of the `displacement_period`
                         candles BEFORE candle `i-1` ("a big candle").

    "Filled": a bullish FVG is considered filled the first time a later bar
    trades back down into the gap, i.e. some `Low[j] <= gap_top` for `j > i`;
    a bearish FVG when some `High[j] >= gap_bottom`. `filled_idx` gives the
    positional index of that first fill bar (NaN if never filled within the
    sample). Because it looks *forward*, `filled_idx` is descriptive only —
    do NOT use it as a live signal; use `fvg_active` for that.

    THE RETRACE INTO THE GAP is that same first fill, reported on the fill bar
    itself, where it is known: `entered_bull` is True on the first bar after a
    bullish gap whose Low trades back down to the gap's top (`entered_bear`:
    the first bar whose High trades back up to a bearish gap's bottom), and
    `entered_top` / `entered_bottom` carry THAT gap's edges on that bar (the
    newest gap when several are entered at once). Look-ahead-free: the flag on
    bar `j` uses only bars `<= j`. This is the "retrace into the FVG" step of a
    sequence (`sequence`), on a bar strictly after the gap formed.

    Returns a DataFrame aligned to the input with columns:
        bull        bool   bullish FVG confirmed on this bar
        bear        bool   bearish FVG confirmed on this bar
        gap_top     float  upper edge of the gap (NaN where no FVG)
        gap_bottom  float  lower edge of the gap (NaN where no FVG)
        filled_idx  float  positional index of first fill bar (NaN = unfilled)
        fvg_active  bool   look-ahead-free: a (still-unfilled) FVG zone
                           exists as of this bar's close
        disp_body, disp_range, disp_body_ratio
                    float  the displacement candle (`i-1`) on flag bars, 0.0 elsewhere
        entered_bull, entered_bear
                    bool   price trades back into a still-open gap on this bar
                           (the retrace), on the first such bar only
        entered_top, entered_bottom
                    float  the entered gap's edges on that bar (NaN elsewhere)

    First 2 bars are False / NaN (warm-up — need 3 candles).
    """
    if displacement_period < 1:
        raise ValueError("fair_value_gaps: displacement_period must be >= 1")
    _open, high, low, close = _ohlc(df)
    n = len(df)
    idx = df.index

    high_2 = high.shift(2)
    low_2 = low.shift(2)

    bull = (high_2 < low).fillna(False)
    bear = (low_2 > high).fillna(False)

    gap_top = pd.Series(np.nan, index=idx)
    gap_bottom = pd.Series(np.nan, index=idx)
    # Bullish gap sits between High[i-2] (bottom) and Low[i] (top).
    gap_top[bull] = low[bull]
    gap_bottom[bull] = high_2[bull]
    # Bearish gap sits between High[i] (bottom) and Low[i-2] (top).
    gap_top[bear] = low_2[bear]
    gap_bottom[bear] = high[bear]

    # Forward-looking "filled" scan (descriptive only).
    filled_idx = np.full(n, np.nan)
    highs = high.to_numpy()
    lows = low.to_numpy()
    bull_a = bull.to_numpy()
    bear_a = bear.to_numpy()
    top_a = gap_top.to_numpy()
    bot_a = gap_bottom.to_numpy()
    for i in range(n):
        if bull_a[i]:
            for j in range(i + 1, n):
                if lows[j] <= top_a[i]:
                    filled_idx[i] = j
                    break
        elif bear_a[i]:
            for j in range(i + 1, n):
                if highs[j] >= bot_a[i]:
                    filled_idx[i] = j
                    break

    # Look-ahead-free "is there an open FVG zone right now": True from the
    # confirmation bar up to (but not including) the fill bar.
    fvg_active = np.zeros(n, dtype=bool)
    for i in range(n):
        if bull_a[i] or bear_a[i]:
            end = int(filled_idx[i]) if not np.isnan(filled_idx[i]) else n
            fvg_active[i:end] = True

    # The displacement candle (i-1), measured on the flag bar i; 0.0 on every
    # other bar. Not NaN: backtesting.py starts next() only once every `self.I`
    # array has a value, so a column that is NaN until the first gap would
    # silently skip the bars before it.
    body = (close - _open).abs()
    flagged = bull | bear
    disp_body = body.shift(1).where(flagged, 0.0)
    disp_range = (high - low).shift(1).where(flagged, 0.0)
    prior_body = body.rolling(displacement_period, min_periods=displacement_period).mean().shift(2)
    disp_body_ratio = (body.shift(1) / prior_body.where(prior_body > 0)).where(flagged, 0.0)

    # The retrace, on the fill bar: known there, so live-safe. Gaps are visited
    # oldest first, so a bar that enters several keeps the newest gap's edges.
    entered_bull = np.zeros(n, dtype=bool)
    entered_bear = np.zeros(n, dtype=bool)
    entered_top = np.full(n, np.nan)
    entered_bottom = np.full(n, np.nan)
    for i in range(n):
        if (bull_a[i] or bear_a[i]) and not np.isnan(filled_idx[i]):
            j = int(filled_idx[i])
            if bull_a[i]:
                entered_bull[j] = True
            else:
                entered_bear[j] = True
            entered_top[j] = top_a[i]
            entered_bottom[j] = bot_a[i]

    return pd.DataFrame(
        {
            "bull": bull,
            "bear": bear,
            "gap_top": gap_top,
            "gap_bottom": gap_bottom,
            "filled_idx": filled_idx,
            "fvg_active": pd.Series(fvg_active, index=idx),
            "disp_body": disp_body,
            "disp_range": disp_range,
            "disp_body_ratio": disp_body_ratio,
            "entered_bull": pd.Series(entered_bull, index=idx),
            "entered_bear": pd.Series(entered_bear, index=idx),
            "entered_top": pd.Series(entered_top, index=idx),
            "entered_bottom": pd.Series(entered_bottom, index=idx),
        },
        index=idx,
    )


# ─── order blocks ──────────────────────────────────────────────────────────

def order_blocks(df: pd.DataFrame, displacement_atr_mult: float = 1.0,
                  atr_period: int = 14) -> pd.DataFrame:
    """
    Order Blocks (OB).

    Definition: flagged on a DISPLACEMENT candle — one whose range (High - Low)
    is greater than `displacement_atr_mult` (default 1.0) times Wilder's ATR
    over `atr_period` bars (default 14, including the displacement candle) —
    when the candle immediately before it has the opposite colour. Bullish: an
    up displacement candle (Close > Open) right after a down candle
    (Close < Open); bearish: a down displacement candle right after an up
    candle. The order block is that ONE previous candle — nothing further back
    is searched — and its zone is that candle's own High and Low (`ob_high`,
    `ob_low`). A candle with Close == Open has no colour. Reported on the
    displacement bar.

    Rule: an OB is the last opposite-colour candle immediately before a
    *displacement* candle.
        bullish OB  =  the last DOWN candle (Close < Open) immediately
                       before an UP displacement candle.
        bearish OB  =  the last UP candle (Close > Open) immediately
                       before a DOWN displacement candle.
    A **displacement** candle is one whose true range exceeds
    `displacement_atr_mult * ATR(atr_period)` (a "strong move"). Direction
    of the displacement is its candle colour (Close vs Open).

    The OB is *confirmed and reported on the displacement bar* (so the
    signal is known one bar after the OB candle itself — no look-ahead).
    The reported zone is the OB candle's own High/Low.

    THE RETRACE INTO THE ORDER BLOCK: `entered_bull` is True on the first bar
    after a bullish OB's displacement bar whose Low trades back down to the
    OB's high (`entered_bear`: the first bar whose High trades back up to a
    bearish OB's low), and `entered_top` / `entered_bottom` carry THAT block's
    high and low on that bar (the newest block when several are entered at
    once). Look-ahead-free: the flag on bar `j` uses only bars `<= j`.

    Returns a DataFrame aligned to the input with columns:
        bull       bool   bullish OB confirmed on this bar
        bear       bool   bearish OB confirmed on this bar
        ob_high    float  high of the OB candle (NaN where no OB)
        ob_low     float  low  of the OB candle (NaN where no OB)
        direction  float  +1.0 bullish, -1.0 bearish, NaN where no OB
        entered_bull, entered_bear
                   bool   price trades back into the block on this bar (the
                          retrace), on the first such bar only
        entered_top, entered_bottom
                   float  the entered block's high and low on that bar (NaN elsewhere)

    First `atr_period` bars are False / NaN (ATR warm-up).
    """
    if displacement_atr_mult <= 0:
        raise ValueError("order_blocks: displacement_atr_mult must be > 0")
    _open, high, low, close = _ohlc(df)
    idx = df.index

    atr = _atr(high, low, close, atr_period)
    rng = high - low
    is_displacement = rng > (displacement_atr_mult * atr)
    up_candle = close > _open
    down_candle = close < _open

    # Displacement direction by candle colour.
    up_disp = is_displacement & up_candle
    down_disp = is_displacement & down_candle

    # OB candle is the *previous* bar. Confirm on the displacement bar.
    prev_down = down_candle.shift(1, fill_value=False)
    prev_up = up_candle.shift(1, fill_value=False)

    bull = (up_disp & prev_down).fillna(False)
    bear = (down_disp & prev_up).fillna(False)

    ob_high = pd.Series(np.nan, index=idx)
    ob_low = pd.Series(np.nan, index=idx)
    direction = pd.Series(np.nan, index=idx)

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    ob_high[bull] = prev_high[bull]
    ob_low[bull] = prev_low[bull]
    direction[bull] = 1.0
    ob_high[bear] = prev_high[bear]
    ob_low[bear] = prev_low[bear]
    direction[bear] = -1.0

    # The retrace into each block, on the first later bar that trades into it.
    n = len(df)
    highs = high.to_numpy(dtype=float)
    lows = low.to_numpy(dtype=float)
    bull_a = bull.to_numpy(dtype=bool)
    bear_a = bear.to_numpy(dtype=bool)
    top_a = ob_high.to_numpy(dtype=float)
    bot_a = ob_low.to_numpy(dtype=float)
    entered_bull = np.zeros(n, dtype=bool)
    entered_bear = np.zeros(n, dtype=bool)
    entered_top = np.full(n, np.nan)
    entered_bottom = np.full(n, np.nan)
    for i in range(n):
        if not (bull_a[i] or bear_a[i]):
            continue
        j = (_first_reach(lows, i + 1, top_a[i], below=True) if bull_a[i]
             else _first_reach(highs, i + 1, bot_a[i], below=False))
        if j < 0:
            continue
        if bull_a[i]:
            entered_bull[j] = True
        else:
            entered_bear[j] = True
        entered_top[j] = top_a[i]
        entered_bottom[j] = bot_a[i]

    return pd.DataFrame(
        {
            "bull": bull,
            "bear": bear,
            "ob_high": ob_high,
            "ob_low": ob_low,
            "direction": direction,
            "entered_bull": pd.Series(entered_bull, index=idx),
            "entered_bear": pd.Series(entered_bear, index=idx),
            "entered_top": pd.Series(entered_top, index=idx),
            "entered_bottom": pd.Series(entered_bottom, index=idx),
        },
        index=idx,
    )


# ─── liquidity sweeps ──────────────────────────────────────────────────────

def liquidity_sweeps(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Liquidity sweeps / stop hunts.

    Definition: the level is the MOST RECENT confirmed swing low (or high) —
    a fixed 5-bar fractal, `swing_points(lookback=2)`, whatever `lookback` is —
    not the lowest or highest of a window. It is usable from the bar after its
    confirmation bar for `lookback` + 1 bars (default 21), until a newer swing
    replaces it. A sell-side sweep (`swept_low`) is a bar whose Low trades
    below that swing low and whose Close is back strictly above it; a buy-side
    sweep (`swept_high`) is a High above the swing high with the Close back
    strictly below it. A close exactly on the level is not a sweep. The swept
    level is `swept_level`. No look-ahead: the decision at bar `i` uses only
    data `<= i`.

    Returns a DataFrame aligned to the input with columns:
        swept_high  bool   buy-side liquidity swept this bar
        swept_low   bool   sell-side liquidity swept this bar
        swept_level float  the swing level that was swept (NaN if none)

    Warm-up: False / NaN until a swing level exists.
    """
    if lookback < 1:
        raise ValueError("liquidity_sweeps: lookback must be >= 1")
    _open, high, low, close = _ohlc(df)
    idx = df.index
    n = len(df)

    sw = swing_points(high, low, lookback=2)
    # Swing level known as of *previous* bar's close (shift 1 — strictly
    # past). `ffill` carries the most recent level; `limit` enforces staleness.
    last_high = sw["swing_high_price"].shift(1).ffill(limit=lookback)
    last_low = sw["swing_low_price"].shift(1).ffill(limit=lookback)

    swept_high = ((high > last_high) & (close < last_high)).fillna(False)
    swept_low = ((low < last_low) & (close > last_low)).fillna(False)

    swept_level = pd.Series(np.nan, index=idx)
    swept_level[swept_high] = last_high[swept_high]
    swept_level[swept_low] = last_low[swept_low]

    return pd.DataFrame(
        {
            "swept_high": swept_high,
            "swept_low": swept_low,
            "swept_level": swept_level,
        },
        index=idx,
    )


# ─── market structure ──────────────────────────────────────────────────────

def market_structure(df: pd.DataFrame, lookback: int = 2) -> pd.DataFrame:
    """
    Market structure: every close through the most recent confirmed swing,
    and the same breaks split by what the previous break was — Break of
    Structure (BOS, continuation) and Market Structure Shift (MSS, a.k.a.
    CHoCH, reversal).

    Definition: a break is the FIRST close through the most recent confirmed
    swing — Close above the last swing high (up) or below the last swing low
    (down), the swing (`swing_points`, fractal size `lookback`) confirmed
    strictly before this bar. Each level breaks at most once; a new swing must
    form before the next break on that side. `close_above_swing_high` and
    `close_below_swing_low` flag EVERY break. `bos_up`/`bos_down` flag a break
    only when the previous break went the SAME way (or there was none yet);
    `mss_up`/`mss_down` only when the previous break went the OTHER way. So a
    close above the swing high after a down break is an `mss_up` and NOT a
    `bos_up`, and a close below the swing low after another down break is a
    `bos_down` and NOT an `mss_down`.

    WHICH COLUMN FOR WHICH WORDS. "A close above/below the most recent
    (confirmed) swing high/low" — whatever the trader calls it, BOS, MSS or a
    shift — is `close_above_swing_high` / `close_below_swing_low`. The
    conditioned columns are for words that state the condition: "in the
    direction of the trend" (`bos_*`), "against the prior structure / a change
    of character" (`mss_*`). Measured in round 82: "a 1-hour close above the
    most recent confirmed swing high" coded as `bos_up` never traded 567 of
    1,121 breaks (P3), and "a close below the most recent swing low" coded as
    `mss_down` dropped 25 of 111 setups (P4); both cards said the plain rule.

      close_above_swing_high == bos_up | mss_up
      close_below_swing_low  == bos_down | mss_down

    A break is detected on the *close* of the bar that breaks the level, and
    the level itself is a confirmed swing from the past — so the signal at
    bar `i` uses only data `<= i`. No look-ahead. `trend` is the direction of
    the most recent break, updated on the break bar.

    Returns a DataFrame aligned to the input with columns:
        close_above_swing_high  bool  every break up (plain, unconditioned)
        close_below_swing_low   bool  every break down (plain, unconditioned)
        bos_up    bool   break up, CONTINUATION ONLY (previous break up, or none)
        bos_down  bool   break down, CONTINUATION ONLY (previous break down, or none)
        mss_up    bool   break up, REVERSAL ONLY (previous break down) — CHoCH
        mss_down  bool   break down, REVERSAL ONLY (previous break up)
        trend     float  direction of the most recent break AS OF this bar (+1/-1/0)

    Warm-up: all False, trend 0, until swings exist and a break occurs.
    """
    if lookback < 1:
        raise ValueError("market_structure: lookback must be >= 1")
    _open, high, low, close = _ohlc(df)
    idx = df.index
    n = len(df)

    sw = swing_points(high, low, lookback=lookback)
    is_sh = sw["is_swing_high"].to_numpy()
    is_sl = sw["is_swing_low"].to_numpy()
    sh_price = sw["swing_high_price"].to_numpy()
    sl_price = sw["swing_low_price"].to_numpy()
    closes = close.to_numpy()

    bos_up = np.zeros(n, dtype=bool)
    bos_down = np.zeros(n, dtype=bool)
    mss_up = np.zeros(n, dtype=bool)
    mss_down = np.zeros(n, dtype=bool)
    trend_arr = np.zeros(n, dtype=float)

    last_sh = np.nan      # most recent confirmed swing-high level
    last_sl = np.nan      # most recent confirmed swing-low level
    sh_broken = True      # has the current last_sh already produced a break?
    sl_broken = True
    trend = 0

    for i in range(n):
        c = closes[i]

        # Break checks use the swing level confirmed strictly before bar i.
        if not np.isnan(last_sh) and not sh_broken and c > last_sh:
            if trend < 0:
                mss_up[i] = True
            else:
                bos_up[i] = True
            trend = 1
            sh_broken = True
        elif not np.isnan(last_sl) and not sl_broken and c < last_sl:
            if trend > 0:
                mss_down[i] = True
            else:
                bos_down[i] = True
            trend = -1
            sl_broken = True

        trend_arr[i] = trend

        # Register swings confirmed AT bar i — they become break candidates
        # for *subsequent* bars only (we already did bar i's break check).
        if is_sh[i] and not np.isnan(sh_price[i]):
            last_sh = sh_price[i]
            sh_broken = False
        if is_sl[i] and not np.isnan(sl_price[i]):
            last_sl = sl_price[i]
            sl_broken = False

    return pd.DataFrame(
        {
            "close_above_swing_high": pd.Series(bos_up | mss_up, index=idx),
            "close_below_swing_low": pd.Series(bos_down | mss_down, index=idx),
            "bos_up": pd.Series(bos_up, index=idx),
            "bos_down": pd.Series(bos_down, index=idx),
            "mss_up": pd.Series(mss_up, index=idx),
            "mss_down": pd.Series(mss_down, index=idx),
            "trend": pd.Series(trend_arr, index=idx),
        },
        index=idx,
    )


# ─── killzones / sessions ──────────────────────────────────────────────────

# Classic ICT killzones, as NEW YORK local hour windows. ICT defines them on
# the New York wall clock, so they move against UTC across daylight saving —
# the NY AM killzone is 12:00–15:00 UTC in winter and 11:00–14:00 UTC in
# summer. With the default `tz='America/New_York'` the timestamp is converted
# to that zone *before* the hour check, so the window tracks local time and DST
# is handled automatically.
#   asia      20:00–00:00 ET   (Asian range / accumulation — WRAPS midnight)
#   london    02:00–05:00 ET   (London open killzone)
#   new_york  07:00–10:00 ET   (New York AM killzone)
# Windows are half-open [start, end): start inclusive, end exclusive. A window
# whose start hour is >= its end hour wraps midnight (the asian range);
# `in_killzone` reads the tuple that way rather than truncating the window.
#
# These hours were 00-04 / 07-10 / 12-15 until 2026-08-05 — the correct UTC
# hours for the same windows, applied as New York local, so every generated
# killzone strategy traded four to five hours late while the comment, the
# docstring, the skill and the tests all agreed with the error. They are now
# asserted against scripts/ictCorpus.ts (the corpus's independently-authored
# statement of what the educators teach) by python-backtester/tests/test_ict.py,
# so a wrong constant cannot ship agreeing only with itself.
KILLZONES: dict[str, tuple[int, int]] = {
    "asia": (20, 0),
    "london": (2, 5),
    "new_york": (7, 10),
}

# The killzones are ICT's SESSION windows — the London open, the New York AM —
# and they happen at the same instants whatever you trade, so New York local is
# the right clock for crypto too. `tz` exists for a caller whose bars follow a
# different local session convention; passing tz='UTC' reads these same hour
# NUMBERS off the UTC wall clock, which is a different set of windows.
DEFAULT_KILLZONE_TZ = "America/New_York"


def _localize_to_tz(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """
    Return `index` expressed in `tz`. A tz-naive index is assumed to be UTC
    (the convention for the backtesting OHLCV feed): localize to UTC first,
    then convert. A tz-aware index is converted directly. Because conversion
    is wall-clock aware, the hour read off the result tracks local time and
    DST is handled automatically by `zoneinfo`/pandas.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(tz)


def in_killzone(
    index: pd.DatetimeIndex, zone: str, tz: str = DEFAULT_KILLZONE_TZ
) -> pd.Series:
    """
    Boolean Series marking bars whose timestamp falls inside an ICT
    killzone, evaluated in exchange-LOCAL time.

    Definition: True when the bar's OPEN time, read on the New York wall clock
    (or `tz`), falls in the zone's hours, half-open [start, end): asia
    20:00-00:00 (wraps midnight), london 02:00-05:00, new_york 07:00-10:00.
    DST is followed automatically.

    `zone` is one of 'asia', 'london', 'new_york'. The hour windows are
    LOCAL to `tz` (half-open [start, end), hours) and are ICT's New York
    definitions:
        asia      20:00–00:00   (wraps midnight)
        london    02:00–05:00
        new_york  07:00–10:00

    `tz` is an IANA timezone name. Keep the default 'America/New_York' — the
    windows ARE New York local, on every instrument, and the boundaries then
    track NY wall clock so DST is handled automatically. Pass another zone only
    when the bars follow a different local session convention; `tz='UTC'` reads
    the same hour numbers off the UTC wall clock, which is a different set of
    windows, not these ones expressed in UTC.

    TIMESTAMP ASSUMPTION: a tz-naive `index` is treated as UTC (the OHLCV
    feed convention) and converted to `tz` before the hour check; a tz-aware
    `index` is converted directly.

    Returns a boolean Series aligned to `index`.
    """
    if zone not in KILLZONES:
        raise ValueError(
            f"in_killzone: unknown zone {zone!r}; "
            f"expected one of {sorted(KILLZONES)}"
        )
    local = _localize_to_tz(index, tz)
    start, end = KILLZONES[zone]
    hours = local.hour
    if start < end:
        mask = (hours >= start) & (hours < end)
    else:
        # The window wraps midnight (the asian range, 20:00–00:00): everything
        # from `start` to the end of the day, plus everything before `end` on
        # the next. Reading it as `start <= h < end` would return nothing.
        mask = (hours >= start) | (hours < end)
    return pd.Series(mask, index=index)


def session(index: pd.DatetimeIndex, tz: str = DEFAULT_KILLZONE_TZ) -> pd.Series:
    """
    Session label per bar: 'asia', 'london', 'new_york', or 'none' for bars
    that fall in no killzone.

    Definition: each bar is labelled with the `in_killzone` zone its open time
    falls in (asia 20:00-00:00, london 02:00-05:00, new_york 07:00-10:00, New
    York wall clock), or 'none'.

    Same local-time windows, `tz` semantics, and DST handling as
    `in_killzone`. Returns a categorical Series aligned to `index`. The
    killzone windows are disjoint, so each bar maps to exactly one label.
    """
    out = pd.Series("none", index=index, dtype="object")
    for name in KILLZONES:
        out[in_killzone(index, name, tz=tz).to_numpy()] = name
    return out.astype("category")


def _minute_of_day(label: str, arg: str) -> int:
    """Parse 'HH:MM' (or 'HH') into minutes past local midnight."""
    text = str(label).strip()
    parts = text.split(":")
    try:
        hour = int(parts[0])
        minute = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        raise ValueError(
            f"between_local_time: {arg}={label!r} is not 'HH:MM' (24-hour, e.g. '09:30')"
        ) from None
    # Hour 24 is accepted only as '24:00' — the end-of-day sentinel some
    # traders write for "through midnight". '24:30' is not a time.
    if (
        len(parts) > 2
        or not (0 <= hour <= 24)
        or not (0 <= minute < 60)
        or (hour == 24 and minute != 0)
    ):
        raise ValueError(
            f"between_local_time: {arg}={label!r} is out of range; expected 'HH:MM' 00:00–24:00"
        )
    return hour * 60 + minute


def between_local_time(
    index: pd.DatetimeIndex,
    start: str,
    end: str,
    tz: str = DEFAULT_KILLZONE_TZ,
) -> pd.Series:
    """
    Boolean Series marking bars inside an ARBITRARY local-time window —
    the general form of `in_killzone`, for sessions a trader names themselves.

    Definition: True when the bar's OPEN time, read on the New York wall clock
    (or `tz`), is at or after `start` and before `end` — half-open, so a bar
    stamped exactly `end` is outside. When `start` is later than `end` the
    window wraps midnight; `start == end` selects nothing. DST is followed
    automatically.

        ny    = between_local_time(df.index, '09:30', '11:30')   # NY cash open
        asia  = between_local_time(df.index, '18:00', '02:00')   # wraps midnight
        london= between_local_time(df.index, '02:00', '05:00')

    `start` and `end` are 'HH:MM' on the **`tz` wall clock** (minute precision,
    which the hour-only killzone windows cannot express). The window is
    half-open [start, end) — the same convention as `in_killzone` — so a bar at
    exactly `end` is OUTSIDE. When `start >= end` the window wraps midnight.

    DST is handled by conversion, not arithmetic: the timestamps are converted
    to `tz` and the wall clock is read there, so '09:30' is 09:30 in New York
    on both sides of a transition. A tz-naive index is assumed UTC, the OHLCV
    feed convention (see `_localize_to_tz`).

    WHY THIS EXISTS: `in_killzone` only offers the three named ICT windows at
    hour granularity, so any trader-specified session ("9:30 to 11:30 ET",
    "Asia 6pm–2am") forced generated strategies to hand-roll the timezone
    conversion. Measured on production 2026-08-28, that hand-rolled arithmetic
    is what failed — twice on one request, once as
    `KeyError: None of [DatetimeIndex([...])] are in the [index]` and once as
    `TypeError: Invalid comparison between dtype=datetime64[ns, America/New_York]
    and Timestamp` — on a strategy whose sessions were all perfectly ordinary.

    Returns a boolean Series aligned to `index`.
    """
    start_m = _minute_of_day(start, "start")
    end_m = _minute_of_day(end, "end")
    local = _localize_to_tz(index, tz)
    minutes = local.hour * 60 + local.minute
    if start_m == end_m:
        # A zero-width window selects nothing. Silently returning "everything"
        # (or wrapping to a full day) would be a rule the trader did not write.
        mask = np.zeros(len(local), dtype=bool)
    elif start_m < end_m:
        mask = (minutes >= start_m) & (minutes < end_m)
    else:
        mask = (minutes >= start_m) | (minutes < end_m)
    return pd.Series(mask, index=index)


def session_extremes(
    df: pd.DataFrame,
    start: str,
    end: str,
    tz: str = DEFAULT_KILLZONE_TZ,
) -> pd.DataFrame:
    """
    Running high/low of the CURRENT session window, plus the completed
    PREVIOUS session's high/low — the levels a liquidity-sweep model hunts.

    Definition: a session is the run of bars inside the `between_local_time`
    window (`start` to `end`, New York wall clock unless `tz`) on one local
    day. `session_high` / `session_low` are the highest High and lowest Low so
    far in the current session (NaN outside it). `prev_high` / `prev_low` are
    the high and low of the last COMPLETED session in the data — on a Monday
    that is Friday's session, after a holiday the last session that traded —
    updated only when a session ends, so a bar never sees the session it is in.
    Once a day's window has ended it IS the last completed session: from the
    first bar after `end` until the next window ends, `prev_high` / `prev_low`
    are that same day's `start`–`end` high and low, so an entry window after
    the range (07:00–08:00, traded 08:00–11:00) reads today's range.

    Returns a DataFrame aligned to `df.index` with columns:
        session_high, session_low   running extremes within the active window
                                    (NaN outside it)
        prev_high, prev_low         the last COMPLETED session's extremes,
                                    forward-filled — safe to reference at any
                                    bar, including inside the next session

    `prev_high`/`prev_low` only ever update when a session ENDS, so a bar can
    never see the extremes of the session it is still inside. That is the
    look-ahead trap this helper exists to close: computing "previous session
    high" with a groupby-max over the session label leaks the current
    session's own future into every bar of it.

    Window semantics, `tz` and DST are exactly `between_local_time`.

    A session ends at the first bar OUTSIDE the window, or when the next bar
    inside it belongs to a later session — a different local start day (a
    window that wraps midnight counts its after-midnight bars as the evening
    before). Regular-session-only equity bars have no bar outside 09:30-16:00:
    the 15:55 bar is followed by the next day's 09:30. ROUND 81 (P5) measured
    what the outside-bar rule alone did there: `prev_high`/`prev_low` were NaN
    on all 100,017 SPY 5m bars and a strategy reading them took 0 trades.
    """
    _, high, low, _ = _ohlc(df)
    inside = between_local_time(df.index, start, end, tz=tz).to_numpy()
    start_m = _minute_of_day(start, "start")
    end_m = _minute_of_day(end, "end")
    local = _localize_to_tz(df.index, tz)
    # The local calendar day, as a day number on the wall clock (DST-safe).
    day = np.asarray(local.tz_localize(None).normalize().asi8) // (86_400 * 10**9)
    if start_m > end_m:
        # Wrapping window: a bar before `end` opened the session the day before.
        early = np.asarray((local.hour * 60 + local.minute) < end_m)
        day = np.where(early, day - 1, day)

    n = len(df)
    sess_hi = np.full(n, np.nan)
    sess_lo = np.full(n, np.nan)
    prev_hi = np.full(n, np.nan)
    prev_lo = np.full(n, np.nan)

    hv = high.to_numpy(dtype=float)
    lv = low.to_numpy(dtype=float)
    cur_hi = np.nan
    cur_lo = np.nan
    last_hi = np.nan
    last_lo = np.nan

    for i in range(n):
        if inside[i]:
            opens_session = i == 0 or not inside[i - 1] or day[i] != day[i - 1]
            if opens_session and i > 0 and inside[i - 1]:
                # The previous session ended with no bar outside the window.
                last_hi = cur_hi
                last_lo = cur_lo
            if opens_session:
                # First bar of a new session — start a fresh accumulation.
                cur_hi = hv[i]
                cur_lo = lv[i]
            else:
                cur_hi = hv[i] if np.isnan(cur_hi) else max(cur_hi, hv[i])
                cur_lo = lv[i] if np.isnan(cur_lo) else min(cur_lo, lv[i])
            sess_hi[i] = cur_hi
            sess_lo[i] = cur_lo
        else:
            if i > 0 and inside[i - 1]:
                # The session just closed: publish its extremes from here on.
                last_hi = cur_hi
                last_lo = cur_lo
                cur_hi = np.nan
                cur_lo = np.nan
        prev_hi[i] = last_hi
        prev_lo[i] = last_lo

    return pd.DataFrame(
        {
            "session_high": sess_hi,
            "session_low": sess_lo,
            "prev_high": prev_hi,
            "prev_low": prev_lo,
        },
        index=df.index,
    )


# ─── sequences: one step, THEN the next, on later bars ────────────────────

# The run's record of every `sequence` call — how far its setups got. Set only
# by the sidecar's zero-entry diagnosis (python-backtester/entry_chain.py) and
# None otherwise, so an ordinary run records nothing.
_SEQUENCE_LOG = _ContextVar("qw_sequence_log", default=None)


def _caller_line():
    """The line of the strategy's own code that called `sequence`, if any."""
    import sys as _sys  # local: never a module attribute a strategy could import

    frame = _sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_filename == "<user_strategy>":
            return frame.f_lineno
        frame = frame.f_back
    return None


def sequence(index, steps, within: int, session=None, reset_daily: bool = True,
             tz: str = DEFAULT_KILLZONE_TZ) -> pd.DataFrame:
    """
    Ordered setup steps — a sweep, THEN a break, THEN a retrace, THEN the
    trigger — each on a LATER bar than the one before, within a window.

    Definition: `steps` is a list of two or more boolean Series (or arrays)
    aligned to `index` (a DatetimeIndex, or a DataFrame whose index is used),
    each one step's EVENT. A step happens on the first bar of each run of True
    values, so a flag that stays True for several bars (a higher-timeframe
    flag forward-filled over its base bars, a "price is inside the zone" mask)
    is one event, on its first bar. Step 1 arms a setup on the bar it happens;
    a later step-1 event re-arms it from that bar (the newest one wins). Step k
    completes on the first bar STRICTLY AFTER the bar step k-1 completed on
    where step k happens; an event on the same bar as the previous step does
    not count. The setup fires on the bar its last step completes if that bar
    is at most `within` bars after step 1's bar, and is then spent until step 1
    happens again; a setup whose window passes expires. With `reset_daily`
    (default True) a setup also expires on the first bar of a new local day
    (New York wall clock unless `tz`), so a sequence never starts in one
    session and finishes in the next. `session=('09:30', '11:00')` ignores
    every event outside that local window (`between_local_time` semantics).
    No look-ahead: the state on bar `i` uses only the steps' values on bars
    `<= i`.

    WHY THIS EXISTS. Measured on the stored TJR runs of 2026-10-11: one
    generation required the bias and the sweep on the same 1-minute bar (3
    sweeps in 198,095 bars); another vetoed its only 2 triggers because its
    target was the swing the trigger had just broken. A setup is steps on
    successive bars, and this helper is that rule written once.

        long = sequence(df.index, [sweeps['swept_low'], ms5['close_above_swing_high'],
                                   fvg5['entered_bull'], ms1['close_above_swing_high']],
                        within=self.setup_window)
        self.long_ready = self.I(lambda: long['fired'].to_numpy(dtype=float), name='long_ready')

    Returns a DataFrame aligned to `index` with columns:
        fired       bool   the last step completed on this bar: the setup is complete
        stage       int    steps the live setup has completed as of this bar (0 = none)
        step1_idx   float  positional index of the live setup's step-1 bar (NaN when none)
        step2_idx, step3_idx, step4_idx, step5_idx, step6_idx
                    float  the bar each later step completed on (NaN until it does),
                           one column per step given

    `result.attrs['reached']` counts, per step, how many setups got that far
    over the whole run — the funnel that says which step a strategy waits on.
    """
    if isinstance(index, pd.DataFrame):
        index = index.index
    idx = pd.DatetimeIndex(index)
    n = len(idx)
    if len(steps) < 2:
        raise ValueError("sequence: give two or more steps")
    if within < 1:
        raise ValueError("sequence: within must be >= 1 bar")
    events = []
    for k, s in enumerate(steps):
        a = s.to_numpy() if hasattr(s, "to_numpy") else np.asarray(s)
        if len(a) != n:
            raise ValueError(f"sequence: step {k + 1} has {len(a)} values for {n} bars")
        on = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0) > 0.5
        prev = np.concatenate([[False], on[:-1]])
        events.append(on & ~prev)
    allowed = (between_local_time(idx, session[0], session[1], tz=tz).to_numpy()
               if session else np.ones(n, dtype=bool))
    local = _localize_to_tz(idx, tz)
    day = np.asarray(local.tz_localize(None).normalize().asi8) // (86_400 * 10**9)

    n_steps = len(steps)
    fired = np.zeros(n, dtype=bool)
    stage_out = np.zeros(n, dtype=int)
    at = np.full((n_steps, n), np.nan)
    reached = [0] * n_steps
    stage = 0
    marks = [-1] * n_steps
    for i in range(n):
        if stage > 0:
            start = marks[0]
            if i - start > within or (reset_daily and day[i] != day[start]):
                stage = 0
        if allowed[i] and events[0][i]:
            stage = 1
            marks = [i] + [-1] * (n_steps - 1)
            reached[0] += 1
        elif stage > 0 and allowed[i] and events[stage][i] and i > marks[stage - 1]:
            marks[stage] = i
            stage += 1
            reached[stage - 1] += 1
            if stage == n_steps:
                fired[i] = True
        stage_out[i] = stage
        for k in range(stage):
            at[k, i] = marks[k]
        if stage == n_steps:
            stage = 0

    out = pd.DataFrame({"fired": fired, "stage": stage_out}, index=index)
    for k in range(n_steps):
        out[f"step{k + 1}_idx"] = at[k]
    out.attrs["reached"] = list(reached)
    log = _SEQUENCE_LOG.get()
    if log is not None:
        log.append({"line": _caller_line(), "steps": n_steps, "within": int(within), "reached": list(reached)})
    return out
