"""
Multi-timeframe (MTF) alignment for `backtesting.py` strategies.

A strategy is fed the FINEST timeframe (e.g. 1-minute bars). This module lets
it compute higher-timeframe (HTF) features (5-minute, 4-hour, daily …) and
align them back onto the base index WITHOUT look-ahead — at base bar `i`, only
HTF bars that have fully CLOSED at/before `i` are visible.

This is a Python port of the proven TypeScript resampler in `lib/resampler.ts`.
It mirrors that file's discipline exactly:

  * **floor / epoch bucketing** — HTF bucket edges are absolute wall-clock
    boundaries (00:00, 00:05, 00:10 … for 5-minute), NOT relative to where the
    data happens to start. Implemented with pandas `origin='epoch'` +
    `closed='left'` + `label='left'`. This matches resampler.ts's
    `Math.floor(epochMinutes / targetMinutes) * targetMinutes`.
  * **last-closed semantics** — resampler.ts's `htfIndexAtLtf[i]` is "the index
    of the last FULLY CLOSED HTF bar as of low-TF bar i (−1 during warm-up)".
    `align_to_base` reproduces exactly this: each HTF row is restamped to its
    CLOSE time, and a forward-fill carries each closed HTF bar forward until the
    next one closes. Warm-up base bars (before the first HTF close) are NaN/False.

────────────────────────────────────────────────────────────────────────────
THE LOOK-AHEAD INVARIANT (the whole point of this module)
────────────────────────────────────────────────────────────────────────────
For an HTF bar that OPENS at `t_open` and CLOSES at `t_close = t_open + rule`,
its value is visible to the base strategy ONLY at base bars whose timestamp is
`>= t_close`. At every base bar strictly before `t_close` the aligned series
reflects the PREVIOUS closed HTF bar (or NaN/False if none has closed yet).

The mechanism is two steps, in `align_to_base`:
  1. restamp index to the HTF CLOSE time — each HTF bar is re-keyed from its
                                            OPEN (left) timestamp to its CLOSE
                                            = `open + to_offset(rule)`. This is
                                            the moment the bar's value first
                                            becomes known. THIS is the
                                            look-ahead guard: a bar is now keyed
                                            at the instant it closed, never
                                            earlier.
  2. `reindex(base_index, method='ffill')` — carry each closed HTF value
                                            forward across the base bars until
                                            the next HTF close. A base bar
                                            strictly before any HTF close can
                                            only ffill from an EARLIER close, so
                                            the still-forming bar is invisible
                                            and warm-up bars are NaN.

Remove the close-time restamp (align to the OPEN instead) and the test in
`tests/test_mtf.py` fails: an HTF bar's value would leak onto base bars inside
the still-forming bucket — classic look-ahead.

DEVIATION FROM SPEC (documented, deliberate). The original spec described this
as `shift(1)` THEN restamp-to-close. Empirically (see the derivation in
`tests/test_mtf.py::TestAlignMechanism`) composing BOTH a `shift(1)` AND a
close-time restamp double-applies the offset: it pushes every HTF value an
extra full HTF bar into the future (stale, not look-ahead) and breaks across
dropped/empty buckets (RTH gaps), where `open_k != open_{k-1} + offset`. The
close-time restamp ALONE is the complete, gap-safe, partial-final-bar-safe
look-ahead guard — the still-forming final bar restamps to a close timestamp no
base bar reaches, so it is never shown without any `shift`. We therefore keep
the restamp and drop the redundant shift. `resampler.ts` achieves the same
invariant differently (it keeps the open index and relies on its own
`lastClosedHtfIndex` book-keeping instead of a restamp); the look-ahead
*semantics* are identical.

PITFALLS handled
  * 24/7 crypto vs RTH stock gaps — pandas `resample` emits empty buckets for
    weekends / overnight gaps; `resample_ohlc` drops all-NaN buckets so an
    empty Saturday does not masquerade as a real HTF bar. The forward-fill in
    `align_to_base` then correctly holds Friday's last closed HTF bar across
    the gap.
  * Partial final bar — the last HTF bucket in a finite dataset is usually
    still forming. The close-time restamp keys it past the end of the data, so
    no base bar reaches it and it is never shown.
  * Boolean features — after `reindex(..., ffill)` warm-up NaNs appear in
    boolean columns. With `cast_bool_false=True` (default) original bool
    columns are coerced back to a real `bool` dtype with warm-up = False, so a
    strategy can test `feat['fvg_active']` without tripping over NaN.

ASSUMPTIONS
  * The base DataFrame's index is a tz-naive (or UTC) DatetimeIndex — the same
    shape `backtesting.py` exposes as `self.data.df`. Bucket boundaries are
    computed in that frame's wall-clock; pass UTC bars for ICT killzone
    correctness (see `qw_features.ict`).

USAGE (from a generated strategy's `init`)
    from qw_features.mtf import htf_feature, htf_ohlc, htf_swing_points
    from qw_features.ict import fair_value_gaps, market_structure

    df = self.data.df                         # base = finest timeframe
    fvg4h = htf_feature(df, '4h', fair_value_gaps)   # 4-hour FVGs on base index
    ms5m  = htf_feature(df, '5m', market_structure)  # 5-minute structure
    h1    = htf_ohlc(df, '1h')                       # last-closed 1h O/H/L/C
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.frequencies import to_offset


# QW interval string → pandas offset alias (pandas >= 2.2 lowercase units).
RULE: dict[str, str] = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "1d": "1D",
}

# OHLCV aggregation — first open, extreme high/low, last close, summed volume.
_OHLC_AGG: dict[str, str] = {
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}


def _resolve_rule(rule: str) -> str:
    """
    Accept either a QW interval string ('5m', '4h', '1d') or a raw pandas
    offset alias ('5min', '4h', '1D'). Returns a pandas alias.
    """
    if rule in RULE:
        return RULE[rule]
    # Assume it is already a pandas alias; validate by constructing the offset.
    try:
        to_offset(rule)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"mtf: unrecognised rule {rule!r}; expected a QW interval "
            f"({sorted(RULE)}) or a pandas offset alias"
        ) from exc
    return rule


def resample_ohlc(base_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample a base OHLCV frame up to a higher timeframe.

    Uses `closed='left', label='left', origin='epoch'` — bucket edges are
    absolute epoch-floored boundaries (matching `lib/resampler.ts`), the bucket
    label is its LEFT (open) timestamp. Aggregates Open=first, High=max,
    Low=min, Close=last, Volume=sum. All-NaN buckets (RTH gaps, weekends) are
    dropped so empty windows never become phantom HTF bars.

    Returns a DataFrame indexed by each HTF bar's OPEN timestamp.
    """
    alias = _resolve_rule(rule)
    cols = [c for c in _OHLC_AGG if c in base_df.columns]
    if "Open" not in cols or "Close" not in cols:
        raise ValueError(
            "mtf.resample_ohlc: base_df needs at least Open/High/Low/Close columns"
        )
    agg = {c: _OHLC_AGG[c] for c in cols}
    htf = base_df.resample(
        alias, closed="left", label="left", origin="epoch"
    ).agg(agg)
    # Drop buckets that contained no base bars (all-NaN OHLC).
    htf = htf.dropna(how="all", subset=[c for c in ("Open", "High", "Low", "Close") if c in htf.columns])
    return htf


def align_to_base(
    htf_obj: pd.Series | pd.DataFrame,
    base_index: pd.Index,
    rule: str,
    *,
    cast_bool_false: bool = True,
) -> pd.Series | pd.DataFrame:
    """
    Align an HTF Series/DataFrame (indexed by HTF OPEN timestamps) back onto
    `base_index` WITHOUT look-ahead.

    Steps (see module docstring for the full invariant and the spec deviation):
      1. restamp the index from each HTF bar's OPEN to its CLOSE time
         (open timestamp + one `rule` offset). This is the look-ahead guard:
         a bar becomes known only at the instant it closes.
      2. `reindex(base_index, method='ffill')` — carry each closed HTF value
         forward to subsequent base bars; the still-forming final bar restamps
         to a future close no base bar reaches, so it is never shown.

    Base bars before the first HTF close become NaN (warm-up). When
    `cast_bool_false=True`, columns that were boolean in the input are cast
    back to bool with warm-up = False.

    Works for both Series and DataFrame inputs.
    """
    alias = _resolve_rule(rule)
    offset = to_offset(alias)

    is_series = isinstance(htf_obj, pd.Series)

    # Remember original bool columns so we can restore them after reindex
    # introduces NaNs (which would otherwise upcast bool → object/float).
    if is_series:
        bool_cols = bool(htf_obj.dtype == bool)
    else:
        bool_cols = [c for c in htf_obj.columns if htf_obj[c].dtype == bool]

    # 1. Restamp from OPEN to CLOSE: each HTF bar is keyed at the instant it
    #    became known (its close). This single step is the complete look-ahead
    #    guard — see the module docstring's DEVIATION note for why no `shift`
    #    is needed (and why adding one would double-apply the offset).
    restamped = htf_obj.copy()
    restamped.index = htf_obj.index + offset

    # 2. Forward-fill onto the base index. A base bar before any HTF close
    #    ffills from an earlier close (or NaN during warm-up); the partial
    #    final HTF bar restamps past the data and is never reached.
    aligned = restamped.reindex(base_index, method="ffill")

    if cast_bool_false:
        if is_series and bool_cols:
            aligned = aligned.where(aligned.notna(), False).astype(bool)
        elif not is_series and bool_cols:
            # reindex upcast each bool column → object with NaN warm-up; coerce
            # them back to a real bool dtype (warm-up = False) in one assign so
            # we never chain-assign into a reindex result.
            coerced = {
                c: aligned[c].where(aligned[c].notna(), False).astype(bool)
                for c in bool_cols
            }
            aligned = aligned.assign(**coerced)

    return aligned


def htf_feature(
    base_df: pd.DataFrame,
    rule: str,
    feature_fn,
    *,
    cast_bool_false: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """
    The workhorse. Resample `base_df` to `rule`, run `feature_fn` on the HTF
    frame, then align the result back onto the base index look-ahead-free.

        htf_feature(self.data.df, '4h', fair_value_gaps)
        htf_feature(self.data.df, '5m', market_structure, lookback=3)

    `feature_fn` must accept the HTF DataFrame (Open/High/Low/Close/Volume,
    DatetimeIndex) and return a DataFrame/Series aligned to it — exactly the
    shape of the `qw_features.ict` detectors.
    """
    htf = resample_ohlc(base_df, rule)
    feat = feature_fn(htf, **kwargs)
    return align_to_base(
        feat, base_df.index, rule, cast_bool_false=cast_bool_false
    )


def htf_ohlc(base_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    The HTF OHLC bars themselves, aligned onto the base index. At each base bar
    the columns hold the Open/High/Low/Close/Volume of the last FULLY closed
    HTF bar (NaN during warm-up).
    """
    htf = resample_ohlc(base_df, rule)
    return align_to_base(htf, base_df.index, rule, cast_bool_false=False)


def htf_swing_points(base_df: pd.DataFrame, rule: str, lookback: int = 2) -> pd.DataFrame:
    """
    HTF fractal swing points aligned onto the base index. Thin wrapper because
    `qw_features.ict.swing_points` takes two Series (High, Low) rather than a
    DataFrame, so it cannot be passed straight to `htf_feature`.
    """
    from qw_features.ict import swing_points  # local import: no package cycle

    htf = resample_ohlc(base_df, rule)
    sw = swing_points(htf["High"], htf["Low"], lookback=lookback)
    return align_to_base(sw, base_df.index, rule, cast_bool_false=True)
