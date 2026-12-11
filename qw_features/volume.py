"""
Volume / VWAP feature primitives for `backtesting.py` strategies — VWAP and
volume-profile concepts that intraday & day traders rely on. Pure pandas/numpy,
no I/O, no network, no global state — safe inside the RestrictedPython sandbox
and callable from a `Strategy.init()` via `self.I(...)`.

    from qw_features.volume import session_vwap, anchored_vwap, vwap_bands, volume_profile
    vwap = session_vwap(df)
    df['above_vwap'] = df['Close'] > vwap

Every function takes a pandas DataFrame with columns
`Open, High, Low, Close, Volume` and a DatetimeIndex (the shape `backtesting.py`
uses) and returns Series/DataFrames aligned to the input length, with NaN for
the warm-up period.

IMPORTANT — no look-ahead bias. Every value at bar `i` uses only data from bars
`<= i`. Session VWAP and the volume profile are computed *cumulatively /
trailing* so a value at bar `i` is fully determined by bars `[session_start..i]`
or `[i-window+1..i]` — appending future bars never changes an already-emitted
value. (`tests/test_volume.py` proves this by truncation.)

TIMEZONE — session resets. `session_vwap` / `vwap_bands` reset at each new
calendar day in `tz` (default 'America/New_York', the US-equity convention).
The reset boundary is computed by converting the (UTC-assumed-if-naive) index
into `tz` and grouping by its local date, reusing the same tz discipline as
`qw_features.ict` (see `ict._localize_to_tz`). Pass `tz='UTC'` for 24/7 crypto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qw_features.ict import _localize_to_tz


# ─── internal helpers ──────────────────────────────────────────────────────

def _ohlcv(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Extract High/Low/Close/Volume as float Series. Raises on missing cols."""
    missing = [c for c in ("High", "Low", "Close", "Volume") if c not in df.columns]
    if missing:
        raise ValueError(f"volume: DataFrame is missing columns {missing}")
    return (
        df["High"].astype(float),
        df["Low"].astype(float),
        df["Close"].astype(float),
        df["Volume"].astype(float),
    )


def _typical_price(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """HLC3 typical price — the standard VWAP price proxy."""
    return (high + low + close) / 3.0


def _session_id(index: pd.DatetimeIndex, tz: str) -> np.ndarray:
    """
    Integer session label per bar = the local calendar date in `tz`, encoded
    as an increasing integer (one id per distinct date). A tz-naive index is
    treated as UTC then converted (same convention as `ict._localize_to_tz`).
    Look-ahead-free: each bar's id depends only on its own timestamp.
    """
    local = _localize_to_tz(index, tz)
    # ordinal day number — monotone, gaps across weekends are irrelevant since
    # we only need a per-bar group key, not contiguity.
    return local.normalize().asi8


# ─── session VWAP ──────────────────────────────────────────────────────────

def session_vwap(df: pd.DataFrame, tz: str = "America/New_York") -> pd.Series:
    """
    Intraday session VWAP that RESETS at each new session (calendar day in
    `tz`).

    At bar `i` (within session `s`):
        VWAP[i] = sum_{j in s, j<=i}(typical[j] * volume[j])
                  / sum_{j in s, j<=i}(volume[j])
    with typical price = (High + Low + Close) / 3. The cumulative sums run only
    from the session's first bar to `i`, so the value depends only on bars
    `<= i` — no look-ahead. The session boundary is the local calendar date in
    `tz` (default 'America/New_York'; pass 'UTC' for crypto).

    DAILY DATA: one bar per day → each bar is its own session → VWAP degrades
    gracefully to that bar's typical price. Zero-volume bars contribute 0 to
    both sums; until any volume has traded in a session the running denominator
    is 0 and VWAP falls back to the cumulative-typical-price mean of the
    session's bars so far (never NaN, never a divide-by-zero artefact).

    Returns a Series aligned to `df.index`.
    """
    high, low, close, volume = _ohlcv(df)
    idx = df.index
    sid = _session_id(idx, tz)
    grouper = pd.Series(sid, index=idx)

    tp = _typical_price(high, low, close)
    pv = tp * volume

    cum_pv = pv.groupby(grouper).cumsum()
    cum_vol = volume.groupby(grouper).cumsum()
    # Within-session running count + cumulative typical price, for the
    # no-volume fallback (e.g. daily bars or a pre-open auction with vol=0).
    cum_tp = tp.groupby(grouper).cumsum()
    cum_n = pd.Series(1.0, index=idx).groupby(grouper).cumsum()

    vwap = np.where(cum_vol.to_numpy() > 0,
                    cum_pv.to_numpy() / np.where(cum_vol.to_numpy() > 0, cum_vol.to_numpy(), 1.0),
                    cum_tp.to_numpy() / cum_n.to_numpy())
    return pd.Series(vwap, index=idx)


def vwap_bands(df: pd.DataFrame, tz: str = "America/New_York", n_std: float = 1.0) -> pd.DataFrame:
    """
    Session VWAP plus ±`n_std` bands at the volume-weighted price dispersion
    accumulated within the session-to-date.

    The band half-width at bar `i` is `n_std * sigma[i]` where `sigma[i]` is the
    volume-weighted standard deviation of the typical price about the running
    session VWAP, using only the session's bars `<= i`:
        var[i] = sum(vol*typical^2)/sum(vol) - VWAP[i]^2
    (the standard one-pass volume-weighted variance). Cumulative within the
    session → look-ahead-free, same `tz` session reset as `session_vwap`.

    For daily data (one bar per session) the dispersion is 0, so upper == lower
    == vwap (the bar's typical price); this is the correct degenerate case.

    Returns a DataFrame aligned to `df.index` with columns:
        vwap   float  session VWAP (= session_vwap)
        upper  float  vwap + n_std * sigma
        lower  float  vwap - n_std * sigma
    """
    high, low, close, volume = _ohlcv(df)
    idx = df.index
    sid = _session_id(idx, tz)
    grouper = pd.Series(sid, index=idx)

    tp = _typical_price(high, low, close)
    pv = tp * volume
    pv2 = tp * tp * volume

    cum_pv = pv.groupby(grouper).cumsum().to_numpy()
    cum_pv2 = pv2.groupby(grouper).cumsum().to_numpy()
    cum_vol = volume.groupby(grouper).cumsum().to_numpy()

    vwap = session_vwap(df, tz=tz).to_numpy()
    has_vol = cum_vol > 0
    safe_vol = np.where(has_vol, cum_vol, 1.0)
    # Volume-weighted variance about the running VWAP; clip tiny negatives that
    # arise from float cancellation. Zero where no volume has traded yet.
    var = np.where(has_vol, cum_pv2 / safe_vol - (cum_pv / safe_vol) ** 2, 0.0)
    sigma = np.sqrt(np.clip(var, 0.0, None))

    return pd.DataFrame(
        {
            "vwap": vwap,
            "upper": vwap + n_std * sigma,
            "lower": vwap - n_std * sigma,
        },
        index=idx,
    )


# ─── anchored VWAP ─────────────────────────────────────────────────────────

def anchored_vwap(df: pd.DataFrame, anchor_index) -> pd.Series:
    """
    VWAP accumulated from a fixed anchor bar forward.

    `anchor_index` is either an integer positional index (`0 <= a < len(df)`)
    or a timestamp (the first bar whose index is `>= anchor_index` becomes the
    anchor). From the anchor bar onward:
        AVWAP[i] = sum_{anchor<=j<=i}(typical[j]*volume[j])
                   / sum_{anchor<=j<=i}(volume[j])
    Bars BEFORE the anchor are NaN. Cumulative from a fixed past point → the
    value at bar `i` uses only bars `<= i`, no look-ahead. (The anchor itself
    is chosen by the caller, typically a confirmed swing / event in the past.)

    Zero-volume fallback inside the anchored window mirrors `session_vwap`:
    cumulative-typical-price mean until any volume trades.

    Returns a Series aligned to `df.index` (NaN before the anchor).
    """
    high, low, close, volume = _ohlcv(df)
    idx = df.index
    n = len(df)

    if isinstance(anchor_index, (int, np.integer)):
        a = int(anchor_index)
        if a < 0:
            a += n
        if not (0 <= a < n):
            raise ValueError(f"anchored_vwap: anchor_index {anchor_index} out of range [0, {n})")
    else:
        ts = pd.Timestamp(anchor_index)
        pos = idx.searchsorted(ts, side="left")
        a = int(pos)
        if a >= n:
            raise ValueError(f"anchored_vwap: anchor timestamp {ts} is after the last bar")

    tp = _typical_price(high, low, close)
    pv = (tp * volume).to_numpy()
    vol = volume.to_numpy()
    tp_a = tp.to_numpy()

    out = np.full(n, np.nan)
    cum_pv = 0.0
    cum_vol = 0.0
    cum_tp = 0.0
    cum_n = 0
    for i in range(a, n):
        cum_pv += pv[i]
        cum_vol += vol[i]
        cum_tp += tp_a[i]
        cum_n += 1
        out[i] = (cum_pv / cum_vol) if cum_vol > 0 else (cum_tp / cum_n)
    return pd.Series(out, index=idx)


# ─── rolling VWAP ──────────────────────────────────────────────────────────

def rolling_vwap(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Trailing-window VWAP over the last `window` bars:
        RVWAP[i] = sum_{i-window+1<=j<=i}(typical[j]*volume[j])
                   / sum_{i-window+1<=j<=i}(volume[j])
    First `window-1` bars are NaN (warm-up). Trailing window → look-ahead-free.
    Falls back to the rolling typical-price mean across any window whose total
    volume is 0.

    Returns a Series aligned to `df.index`.
    """
    if window < 1:
        raise ValueError("rolling_vwap: window must be >= 1")
    high, low, close, volume = _ohlcv(df)
    idx = df.index

    tp = _typical_price(high, low, close)
    pv = tp * volume

    roll_pv = pv.rolling(window).sum()
    roll_vol = volume.rolling(window).sum()
    roll_tp = tp.rolling(window).mean()

    has_vol = roll_vol > 0
    rvwap = (roll_pv / roll_vol.where(has_vol)).where(has_vol, roll_tp)
    return pd.Series(rvwap.to_numpy(), index=idx)


# ─── volume profile ────────────────────────────────────────────────────────

def volume_profile(
    df: pd.DataFrame,
    window: int = 120,
    bins: int = 24,
    value_area: float = 0.70,
) -> pd.DataFrame:
    """
    Trailing-window volume profile: per bar, the Point of Control (POC) and the
    Value Area High / Low.

    For each bar `i` the profile is built over the TRAILING window
    `[i-window+1 .. i]` (look-ahead-free — only past+current bars):
      * the window's [min Low, max High] price range is split into `bins`
        equal-width price buckets;
      * each bar's Volume is assigned to the bucket containing its typical
        price (HLC3);
      * `poc` = mid-price of the highest-volume bucket;
      * the value area expands OUTWARD from the POC bucket — greedily adding
        the larger of the two adjacent buckets — until it contains at least
        `value_area` (default 70%) of the window's total volume. `vah` / `val`
        are the high / low edges of the resulting contiguous bucket span.

    First `window-1` bars are NaN (warm-up). A window with zero total volume
    yields NaN for that bar.

    COST — O(n * window) to gather each window's prices/volumes plus
    O(n * bins) for the per-window binning, i.e. roughly
    O(n * (window + bins)). For ~15k bars with window=120, bins=24 that is on
    the order of a couple million operations — comfortably sub-second. It is an
    explicit Python loop over bars (not vectorised) because each window needs an
    independent histogram + value-area walk; keep `window` and `bins` modest on
    very long series.

    Returns a DataFrame aligned to `df.index` with columns:
        poc  float  price of the maximum-volume bin (bin mid-price)
        vah  float  value-area high (upper edge of the value-area span)
        val  float  value-area low  (lower edge of the value-area span)
    """
    if window < 1:
        raise ValueError("volume_profile: window must be >= 1")
    if bins < 1:
        raise ValueError("volume_profile: bins must be >= 1")
    if not (0.0 < value_area <= 1.0):
        raise ValueError("volume_profile: value_area must be in (0, 1]")

    high, low, close, volume = _ohlcv(df)
    idx = df.index
    n = len(df)

    highs = high.to_numpy()
    lows = low.to_numpy()
    tp = _typical_price(high, low, close).to_numpy()
    vols = volume.to_numpy()

    poc = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    val = np.full(n, np.nan)

    for i in range(window - 1, n):
        lo = i - window + 1
        w_high = highs[lo:i + 1]
        w_low = lows[lo:i + 1]
        w_tp = tp[lo:i + 1]
        w_vol = vols[lo:i + 1]

        total_vol = w_vol.sum()
        if total_vol <= 0:
            continue

        price_min = w_low.min()
        price_max = w_high.max()
        if price_max <= price_min:
            # Degenerate flat window — POC is that single price, no spread.
            poc[i] = price_min
            vah[i] = price_max
            val[i] = price_min
            continue

        edges = np.linspace(price_min, price_max, bins + 1)
        # Bucket each bar by its typical price; clip the top edge into bin-1.
        bucket = np.clip(
            ((w_tp - price_min) / (price_max - price_min) * bins).astype(int),
            0, bins - 1,
        )
        bin_vol = np.zeros(bins)
        np.add.at(bin_vol, bucket, w_vol)

        poc_bin = int(np.argmax(bin_vol))
        mids = (edges[:-1] + edges[1:]) / 2.0
        poc[i] = mids[poc_bin]

        # Expand the value area outward from the POC bin.
        lo_bin = hi_bin = poc_bin
        acc = bin_vol[poc_bin]
        target = value_area * total_vol
        while acc < target and (lo_bin > 0 or hi_bin < bins - 1):
            below = bin_vol[lo_bin - 1] if lo_bin > 0 else -1.0
            above = bin_vol[hi_bin + 1] if hi_bin < bins - 1 else -1.0
            if above >= below:
                hi_bin += 1
                acc += bin_vol[hi_bin]
            else:
                lo_bin -= 1
                acc += bin_vol[lo_bin]
        vah[i] = edges[hi_bin + 1]
        val[i] = edges[lo_bin]

    return pd.DataFrame({"poc": poc, "vah": vah, "val": val}, index=idx)
