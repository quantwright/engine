"""
Release dates of scheduled events, from official records — never typed from memory.

LIVE 2026-10-07 (chat_muybxmep_f5e3b333cf): "buy at the close 5 trading days
before each earnings release" on AAPL was written with 32 earnings dates typed
from the model's memory into the code; one was wrong. A strategy now reads the
dates here instead:

    from qw_features.events import event_dates, bars_until, bars_since, in_window

    # On each bar, how many bars until the next AAPL earnings release day (0 ON it).
    until = bars_until(self.data.index, 'earnings', 'AAPL')
    self.until = self.I(lambda: until.to_numpy(dtype=float), name='bars_to_earnings')

Kinds and where the app reads them (lib/events/):
    'fomc'      FOMC statements           federalreserve.gov calendars + statements
    'cpi'       CPI releases              bls.gov release archive + schedule
    'nfp'       Employment Situation      bls.gov release archive + schedule
    'earnings'  a company's earnings      SEC EDGAR 8-K filings, Item 2.02
                releases (ticker needed)  ("Results of Operations"), 2003 on

The app sends the dates WITH the run (`events` on /run); nothing here touches
the network. The ticker must be written as a string literal in the call —
`bars_until(self.data.index, 'earnings', 'AAPL')` — because the app reads the
code to know which company's filings to load.

Two things every result built on these says (lib/events/runEvents.ts):
  * the dates are the ACTUAL release dates; a company usually announces its
    date a few weeks ahead (FOMC and BLS dates a year ahead), so a rule acting
    further ahead than that uses a date that was not yet public;
  * an Item 2.02 filing is usually the quarterly release, but can be a
    preliminary or corrected result — close pairs are named on the card.

Bar mapping. Daily bars (median spacing of 20 hours or more) are matched by
date: a release belongs to the first bar dated on or after its New York date.
Intraday bars are matched by instant: the bar whose span contains the release
time, else the first bar after it; a release with no published time of day
belongs to the first bar of its New York date.
"""
from __future__ import annotations

import contextvars
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

KINDS = ("fomc", "cpi", "nfp", "earnings")

# Set by the engine (python-backtester/server.py `run`) for the duration of one
# run: {"events": <the payload the app sent>, "used": set()}.
_RUN: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar("qw_run_events", default=None)


def _activate(payload: Optional[Dict[str, Any]]):
    """Engine-only: make `payload` the dates this run reads. Returns the reset token."""
    return _RUN.set({"events": payload or {}, "used": set(), "supplied": payload is not None})


def _used() -> list:
    """Engine-only: the (kind, ticker) pairs this run read, for the card's provenance line."""
    state = _RUN.get()
    if not state:
        return []
    return [{"kind": k, "ticker": t} for (k, t) in sorted(state["used"], key=lambda x: (x[0], x[1] or ""))]


def _rows(kind: str, ticker: Optional[str]) -> list:
    if kind not in KINDS:
        raise ValueError(f"unknown event kind {kind!r}: use one of {', '.join(repr(k) for k in KINDS)}")
    state = _RUN.get()
    if not state or not state.get("supplied"):
        raise RuntimeError(
            "event dates were not supplied to this run: import the helpers with "
            "`from qw_features.events import ...` so the app loads them"
        )
    events = state["events"]
    if kind == "earnings":
        if not ticker or not isinstance(ticker, str):
            raise ValueError("earnings dates need the company: e.g. bars_until(self.data.index, 'earnings', 'AAPL')")
        t = ticker.strip().upper()
        table = (events.get("earnings") or {})
        if t not in table:
            raise ValueError(
                f"earnings dates for {t} were not loaded for this run: write the ticker as a string literal "
                f"in the call, e.g. bars_until(self.data.index, 'earnings', '{t}')"
            )
        rows = table[t]
        state["used"].add(("earnings", t))
        return rows
    rows = events.get(kind)
    if rows is None:
        raise ValueError(f"{kind} dates were not loaded for this run")
    state["used"].add((kind, None))
    return rows


def event_dates(kind: str, ticker: Optional[str] = None) -> pd.DataFrame:
    """
    The releases of `kind` (for 'earnings', of `ticker`), oldest first.

    Columns: `date` (the New York calendar date, tz-naive midnight Timestamp),
    `at` (the release instant in UTC, NaT where the official record states no
    time), `session` ('before-open' / 'during-session' / 'after-close' /
    'unknown' — earnings only, else 'unknown'), `scheduled` (True for a date
    announced but not yet reached).
    """
    rows = _rows(kind, ticker)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([r.get("date") for r in rows]),
            "at": pd.to_datetime([r.get("at") for r in rows], utc=True),
            "session": [r.get("session") or "unknown" for r in rows],
            "scheduled": [bool(r.get("scheduled")) for r in rows],
        }
    )
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def _series(values: np.ndarray, index) -> pd.Series:
    """The per-bar result as a Series on the bars' own index, so `.to_numpy()`,
    `.astype(float)` and positional `.iloc` all work (live 2026-10-12: a first
    draft called `.to_numpy(dtype=float)` on the array this used to return)."""
    return pd.Series(values, index=pd.Index(index))


def _bar_index(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def _is_daily(idx: pd.DatetimeIndex) -> bool:
    if len(idx) < 2:
        return True
    gaps = np.diff(idx.asi8)
    return float(np.median(gaps)) >= 20 * 3600 * 1e9


def _release_positions(idx: pd.DatetimeIndex, kind: str, ticker: Optional[str]) -> tuple:
    """
    For each release: the position of its bar in `idx`, or len(idx) when it is
    after the last bar (-1 never: a release before the first bar is dropped).
    Returns (positions, dates) for releases at or after the first bar.
    """
    ev = event_dates(kind, ticker)
    n = len(idx)
    if n == 0 or ev.empty:
        return np.array([], dtype=np.int64), pd.DatetimeIndex([])
    rel_days = ev["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    if _is_daily(idx):
        bar_days = idx.tz_localize(None).normalize().asi8
        pos = np.searchsorted(bar_days, rel_days, side="left")
        keep = rel_days >= bar_days[0]
    else:
        opens = idx.asi8
        step = int(np.median(np.diff(opens))) if n > 1 else 0
        ny_days = idx.tz_convert("America/New_York").tz_localize(None).normalize().asi8
        pos = np.empty(len(ev), dtype=np.int64)
        keep = np.zeros(len(ev), dtype=bool)
        for j, (day, at) in enumerate(zip(rel_days, ev["at"])):
            if pd.isna(at):
                # No published time: the release belongs to its New York date's first bar.
                pos[j] = np.searchsorted(ny_days, day, side="left")
                keep[j] = day >= ny_days[0]
                continue
            a = at.value
            k = int(np.searchsorted(opens, a, side="right")) - 1
            pos[j] = k if (k >= 0 and a < opens[k] + step) else k + 1
            keep[j] = a >= opens[0]
    # A release before the first bar has no bar here.
    return pos[keep], pd.DatetimeIndex(ev["date"][keep])


def bars_until(index, kind: str, ticker: Optional[str] = None) -> pd.Series:
    """
    For each bar of `index`, the number of bars until the bar of the next
    release (0 on that bar), as floats; NaN where no release lies ahead.

    On daily bars a release after the data ends is counted in weekdays past the
    last bar, so the value on a bar does not depend on how many bars follow it.
    """
    idx = _bar_index(index)
    n = len(idx)
    out = np.full(n, np.nan)
    pos, dates = _release_positions(idx, kind, ticker)
    if n == 0 or len(pos) == 0:
        return _series(out, index)
    daily = _is_daily(idx)
    last_day = idx.tz_localize(None).normalize()[-1] if daily else None
    # Walk releases newest first, filling each bar with the distance to the nearest one at or after it.
    order = np.argsort(pos, kind="stable")
    pos, dates = pos[order], dates[order]
    targets = np.full(n, np.nan)
    j = len(pos) - 1
    nxt = np.nan
    if daily:
        beyond = [d for p, d in zip(pos, dates) if p >= n]
        if beyond:
            first_beyond = min(beyond)
            extra = int(np.busday_count(last_day.date(), first_beyond.date()))
            nxt = (n - 1) + extra
    for i in range(n - 1, -1, -1):
        while j >= 0 and pos[j] >= i:
            if pos[j] < n:
                nxt = float(pos[j])
            j -= 1
        targets[i] = nxt
    out = targets - np.arange(n)
    return _series(out, index)


def bars_since(index, kind: str, ticker: Optional[str] = None) -> pd.Series:
    """For each bar, the number of bars since the most recent release's bar (0 on it); NaN before the first."""
    idx = _bar_index(index)
    n = len(idx)
    out = np.full(n, np.nan)
    pos, _ = _release_positions(idx, kind, ticker)
    pos = np.sort(pos[pos < n])
    if n == 0 or len(pos) == 0:
        return _series(out, index)
    last = np.nan
    j = 0
    for i in range(n):
        while j < len(pos) and pos[j] <= i:
            last = float(pos[j])
            j += 1
        out[i] = i - last
    return _series(out, index)


def in_window(index, kind: str, minutes_before: float, minutes_after: float, ticker: Optional[str] = None) -> pd.Series:
    """
    For INTRADAY bars: True on each bar whose span overlaps the window from
    `minutes_before` before a release to `minutes_after` after it. A release
    whose official record states no time of day marks no bar. Daily bars carry
    no time of day: use `bars_until(...) == 0` for the release day instead.
    """
    idx = _bar_index(index)
    if _is_daily(idx):
        raise ValueError("in_window needs intraday bars; on daily bars use bars_until(index, kind) == 0 for the release day")
    if minutes_before < 0 or minutes_after < 0:
        raise ValueError("in_window: minutes_before and minutes_after are distances, 0 or more")
    ev = event_dates(kind, ticker)
    opens = idx.asi8
    step = int(np.median(np.diff(opens))) if len(opens) > 1 else 0
    out = np.zeros(len(idx), dtype=bool)
    for at in ev["at"]:
        if pd.isna(at):
            continue
        lo = at.value - int(minutes_before * 60e9)
        hi = at.value + int(minutes_after * 60e9)
        # Bars [open, open+step) overlapping [lo, hi].
        first = int(np.searchsorted(opens, lo - step, side="right"))
        last = int(np.searchsorted(opens, hi, side="right"))
        for k in range(max(0, first), min(len(opens), last)):
            if opens[k] + step > lo and opens[k] <= hi:
                out[k] = True
    return _series(out, index)
