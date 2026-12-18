"""
Portfolio engine: ONE account that moves money between several symbols.

backtesting.py runs one instrument per account, so a rotation ("each month hold
whichever of SPY, QQQ, IWM had the best 3-month return"), an equal-weight basket
rebalanced monthly or a top-N by a ranking cannot run on it. This is a small,
deterministic engine for that one shape, and nothing else:

  * DAILY bars for 2..10 symbols, aligned on the dates EVERY symbol has a bar
    (a date one symbol lacks is dropped for all of them, and counted).
  * The trader's strategy is a function, `weights(history, date)`, returning a
    target weight per symbol. It is called at the CLOSE of each decision bar
    with `history` holding every bar up to and including that bar and nothing
    after it (copies, so nothing can reach the rest of the frame).
  * The account trades to those weights at the NEXT bar's OPEN.
  * Costs are charged on every traded dollar: half the round-trip commission
    plus one side of slippage on each buy and each sell — so a full round trip
    costs `commission + 2 x slippage`, the product's single-symbol convention
    (lib/defaultCosts.ts).
  * Weights summing below 1 leave the rest in CASH (earning nothing). Weights
    summing above 1 are scaled down to 1 and counted: the engine never borrows.
    A negative weight (a short) is refused.
  * Fractional shares; no interest on cash.
  * Shorts (D181 P11, beta.multi_symbol), only when the request allows them: a
    negative weight is a short, the GROSS exposure (longs plus shorts) is
    capped at 1 and scaled down and counted above it (the engine still never
    borrows cash), and each short holding pays the stock-borrow fee at the
    kit's formula (quantwright/costs.py `Costs.carry`, as /run's
    `_borrow_charged_strategy`): its fill notional x the symbol's annual rate x
    calendar days held / 365, accrued at the start of each bar for the days
    since the last. Without the allowance a negative weight is refused, byte
    for byte as before.
  * Cash dividends (engine v2, 2026-10-12), when the request carries the data
    vendor's dividend record: at the START of each ex-date bar, before that
    bar's fill, cash moves by shares held x the dividend, exactly as
    server.py `_dividend_credited_strategy` does for one symbol — a buyer at
    the ex-date open gets nothing, a seller there keeps it. Fills stay at
    prices that traded. The strategy reads them too: `history` carries a
    `Dividend` column (cash per share on its ex-date, 0 elsewhere), so a
    "total return" ranking can count them. The equal-weight benchmark is
    paid the same dividends in cash. Without the record the run is a price
    return, byte for byte as before, and no `Dividend` column exists.

The decision dates are the engine's, not the strategy's: the first is the bar
before the tested window opens (so the account is invested from the window's
first open), then the last bar of each period (day, ISO week, month, quarter).

THE LOOK-AHEAD PROBE. The same idea as lib/lookAheadProbe.ts, on decisions
instead of trades: re-run the engine on the bars cut short at four points of the
window and compare every decision made before the cut. A strategy that sees only
the past cannot change a decision when later bars are removed; a change is a
leak — through the engine or anything else — and a second run of the same cut
rules out a strategy that draws random numbers.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ENGINE_VERSION = 2
MAX_SYMBOLS = 10
MIN_SYMBOLS = 2
REBALANCE_FREQUENCIES = ("daily", "weekly", "monthly", "quarterly")
TRADING_DAYS_PER_YEAR = 252
# Where the probe cuts the tested window (lib/lookAheadProbe.ts ORDINARY_PROBE_CUTS).
PROBE_CUTS = (0.27, 0.41, 0.55, 0.7)
# Decisions the full run must have made before the latest cut for "clean" to mean anything.
PROBE_MIN_DECISIONS = 5
# Weights within this of a sum of 1 are a sum of 1 (1/3 + 1/3 + 1/3 and friends).
WEIGHT_SUM_TOLERANCE = 1e-9
# A rebalance whose every trade is below this fraction of the account trades nothing.
DUST_FRACTION = 1e-9
COLUMNS = ("Open", "High", "Low", "Close", "Volume")
DIVIDEND_COLUMN = "Dividend"


class PortfolioError(ValueError):
    """A problem with the inputs or with what the strategy returned, said in the trader's terms."""


# ─── Data ──────────────────────────────────────────────────────────────────


def align_bars(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DatetimeIndex, Dict[str, pd.DataFrame], Dict[str, int]]:
    """The dates every symbol has a bar on, each symbol's bars on them, and per
    symbol the bars inside the common span dropped because another symbol had
    no bar that day."""
    common: Optional[pd.DatetimeIndex] = None
    for df in frames.values():
        common = df.index if common is None else common.intersection(df.index)
    if common is None or len(common) == 0:
        raise PortfolioError("the symbols share no trading dates, so there is nothing to hold them on together")
    common = common.sort_values()
    first, last = common[0], common[-1]
    aligned: Dict[str, pd.DataFrame] = {}
    dropped: Dict[str, int] = {}
    for sym, df in frames.items():
        inside = df[(df.index >= first) & (df.index <= last)]
        dropped[sym] = int(len(inside) - len(common))
        aligned[sym] = df.loc[common, list(COLUMNS)]
    return common, aligned, dropped


def dividends_on_index(
    index: pd.DatetimeIndex,
    symbols: List[str],
    dividends: Optional[Dict[str, List[Dict[str, Any]]]],
) -> Optional[np.ndarray]:
    """The request's dividends as a (bars x symbols) array of cash per share,
    each on the first common bar on or after its ex-date: holdings change only
    at a common bar's open, so a position held at the close before an ex-date
    another symbol had no bar on was still held into it, and is paid at the
    start of the next common bar. One before the first common bar was never
    held. None when the request carried no record (a price return)."""
    if dividends is None:
        return None
    out = np.zeros((len(index), len(symbols)))
    pos = {sym: j for j, sym in enumerate(symbols)}
    for sym, items in dividends.items():
        j = pos.get(str(sym).upper())
        if j is None:
            continue
        for d in items or []:
            amount = float(d.get("amount") or 0.0)
            if not math.isfinite(amount) or amount <= 0:
                continue
            # The same reading of a date as `frame_from_bars`: UTC, then the calendar day.
            at = pd.to_datetime(d.get("date"), utc=True).tz_convert(None).normalize()
            if at < index[0]:
                continue
            b = int(index.searchsorted(at, side="left"))
            if b < len(index):
                out[b, j] += amount
    return out


def with_dividend_column(aligned: Dict[str, pd.DataFrame], symbols: List[str], div: Optional[np.ndarray]) -> Dict[str, pd.DataFrame]:
    """Each symbol's bars with its `Dividend` column, when the run carries the record."""
    if div is None:
        return aligned
    out: Dict[str, pd.DataFrame] = {}
    for j, sym in enumerate(symbols):
        df = aligned[sym].copy()
        df[DIVIDEND_COLUMN] = div[:, j]
        out[sym] = df
    return out


def frame_from_bars(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """One symbol's bars as a frame indexed by trading DATE (UTC calendar day),
    columns Open/High/Low/Close/Volume. A repeated or out-of-order date is refused, in the engine's words
    (server.py, strictly increasing time order): keeping the last of two bars silently was the bug (9-B3)."""
    if not rows:
        raise PortfolioError("a symbol was sent with no bars")
    idx = pd.to_datetime([r.get("date") for r in rows], utc=True).tz_convert(None).normalize()
    if len(idx) > 1:
        bad = np.flatnonzero(~(idx[1:] > idx[:-1]) & ~(pd.isna(idx[1:]) | pd.isna(idx[:-1])))
        if bad.size:
            i = int(bad[0]) + 1
            kind = "repeats the time of" if idx[i] == idx[i - 1] else "is earlier than"
            raise PortfolioError(
                f"Bars must be in strictly increasing time order. Bar {i} ({rows[i].get('date')}) {kind} "
                f"bar {i - 1} ({rows[i - 1].get('date')}). Remove the repeated or out-of-order rows and send the history again."
            )
    df = pd.DataFrame(
        {
            "Open": [float(r["open"]) for r in rows],
            "High": [float(r["high"]) for r in rows],
            "Low": [float(r["low"]) for r in rows],
            "Close": [float(r["close"]) for r in rows],
            "Volume": [float(r.get("volume") or 0.0) for r in rows],
        },
        index=idx,
    )
    if (df["Open"] <= 0).any() or (df["Close"] <= 0).any():
        raise PortfolioError("a bar has an open or close at or below zero, which no account can trade at")
    return df


# ─── Decisions ─────────────────────────────────────────────────────────────


def _period_key(ts: pd.Timestamp, rebalance: str) -> Any:
    if rebalance == "daily":
        return ts
    if rebalance == "weekly":
        iso = ts.isocalendar()
        return (int(iso[0]), int(iso[1]))
    if rebalance == "monthly":
        return (ts.year, ts.month)
    if rebalance == "quarterly":
        return (ts.year, (ts.month - 1) // 3)
    raise PortfolioError(f"unknown rebalance frequency '{rebalance}' (use one of {', '.join(REBALANCE_FREQUENCIES)})")


def decision_bars(index: pd.DatetimeIndex, start: int, rebalance: str) -> List[int]:
    """The bars at whose close the strategy decides. The first is the bar
    before the window (the account is invested from the window's first open);
    then the last bar of each period, up to the second-to-last bar (the last
    bar has no next open to trade at)."""
    T = len(index)
    if T - start < 2:
        raise PortfolioError("the tested window needs at least 2 common bars")
    first = start - 1 if start >= 1 else 0
    keys = [_period_key(ts, rebalance) for ts in index]
    out = [first]
    for d in range(max(start, first + 1), T - 1):
        if keys[d] != keys[d + 1]:
            out.append(d)
    return out


def history_through(aligned: Dict[str, pd.DataFrame], d: int) -> Dict[str, pd.DataFrame]:
    """What the strategy sees at the close of bar `d`: every bar up to and
    including it, as copies — a view's `.values.base` would reach the rest."""
    return {sym: df.iloc[: d + 1].copy() for sym, df in aligned.items()}


def validated_weights(raw: Any, symbols: List[str], when: str, allow_short: bool = False) -> Tuple[np.ndarray, bool]:
    """The strategy's answer as a weight vector in `symbols` order, and whether
    it had to be scaled down to a sum of 1 (the engine does not borrow). With
    `allow_short`, a negative weight is a short and the sum scaled is the gross
    one, longs plus shorts."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise PortfolioError(
            f"weights() must return a dict of symbol to weight; on {when} it returned {type(raw).__name__}"
        )
    w = np.zeros(len(symbols))
    pos = {s: i for i, s in enumerate(symbols)}
    for key, value in raw.items():
        sym = str(key).upper()
        if sym not in pos:
            raise PortfolioError(
                f"weights() returned a weight for '{key}' on {when}, which is not one of the symbols in this portfolio ({', '.join(symbols)})"
            )
        try:
            x = float(value)
        except (TypeError, ValueError):
            raise PortfolioError(f"weights() returned a non-number for {sym} on {when}: {value!r}") from None
        if not math.isfinite(x):
            raise PortfolioError(
                f"weights() returned {x} for {sym} on {when}; return 0 (or leave the symbol out) when there is not enough history yet"
            )
        if x < 0 and not allow_short:
            raise PortfolioError(
                f"weights() returned a negative weight for {sym} on {when}; a portfolio run here is long-only (weights 0 or more)"
            )
        w[pos[sym]] += x
    total = float(np.abs(w).sum()) if allow_short else float(w.sum())
    scaled = False
    if total > 1.0 + WEIGHT_SUM_TOLERANCE:
        w = w / total
        scaled = True
    return w, scaled


# ─── The account ───────────────────────────────────────────────────────────


def _post_trade_value(value: float, held: np.ndarray, target: np.ndarray, cost: np.ndarray) -> float:
    """The account value after this rebalance's costs, V', solving
    V' = V - sum_j cost_j * |target_j * V' - held_j|. The map is a contraction
    (cost_j * sum(target) < 1), so a few iterations reach float precision."""
    vp = value
    for _ in range(200):
        nxt = value - float(np.sum(cost * np.abs(target * vp - held)))
        if abs(nxt - vp) <= 1e-13 * max(1.0, abs(value)):
            return nxt
        vp = nxt
    return vp


def run_engine(
    index: pd.DatetimeIndex,
    aligned: Dict[str, pd.DataFrame],
    symbols: List[str],
    weights_fn: Callable[[Dict[str, pd.DataFrame], pd.Timestamp], Any],
    *,
    start: int,
    rebalance: str,
    cost_per_side: np.ndarray,
    cash: float,
    end: Optional[int] = None,
    dividends: Optional[np.ndarray] = None,
    borrow: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """One pass over bars [0, end). `borrow`: shorts allowed, each symbol's
    annual borrow rate (fractions); None, long only, as before. Returns the raw ledger: the decisions (bar ->
    weight vector), each fill, the close marks over the window, the account
    values at each fill (for the per-period returns) and, on a run carrying
    dividends, each credit (bar, cash), one per symbol paid."""
    T = len(index) if end is None else end
    idx = index[:T]
    opens = np.column_stack([aligned[s]["Open"].to_numpy()[:T] for s in symbols])
    closes = np.column_stack([aligned[s]["Close"].to_numpy()[:T] for s in symbols])
    view = {s: aligned[s].iloc[:T] for s in symbols}
    decide_at = decision_bars(idx, start, rebalance)
    decide_set = set(decide_at)

    shares = np.zeros(len(symbols))
    cash_bal = float(cash)
    decisions: Dict[int, np.ndarray] = {}
    scaled_at: Dict[int, bool] = {}
    fills: List[Dict[str, Any]] = []
    marks: List[float] = []
    cash_marks: List[float] = []
    fill_values: List[float] = []
    credits: List[Tuple[int, float]] = []
    pending: Optional[Tuple[int, np.ndarray]] = None
    allow_short = borrow is not None
    # Each short holding's notional at the fill that set it (0 for a long or no holding), and the borrow paid.
    short_notional = np.zeros(len(symbols))
    borrow_paid = 0.0
    prev_t: Optional[int] = None

    for t in range(min(decide_at[0], start), T):
        # Borrow first: a short held into this bar pays for the calendar days since the last one.
        if allow_short and prev_t is not None and short_notional.any():
            days = (idx[t] - idx[prev_t]).total_seconds() / 86400.0
            fee = float((short_notional * borrow).sum()) * max(0.0, days) / 365.0
            cash_bal -= fee
            borrow_paid += fee
        prev_t = t
        # Dividends first: the holder at the last close is paid at the start of
        # the ex-date bar, before this bar's fill moves anything.
        if dividends is not None:
            per = shares * dividends[t]
            paid = np.nonzero(per)[0]
            if len(paid):
                cash_bal += float(per.sum())
                credits.extend((t, float(per[j])) for j in paid)
        if pending is not None:
            d, target = pending
            pending = None
            px = opens[t]
            held = shares * px
            value = cash_bal + float(held.sum())
            vp = _post_trade_value(value, held, target, cost_per_side)
            traded = np.abs(target * vp - held)
            fill_values.append(value)
            if float(traded.sum()) <= DUST_FRACTION * value:
                fills.append({"decided": d, "filled": t, "traded": 0.0, "cost": 0.0, "value": value, "trades": False})
            else:
                cost = value - vp
                shares = target * vp / px
                cash_bal = vp - float((target * vp).sum())
                if allow_short:
                    short_notional = np.where(shares < 0, -shares * px, 0.0)
                fills.append({"decided": d, "filled": t, "traded": float(traded.sum()), "cost": cost, "value": value, "trades": True})
        if t >= start:
            mark = cash_bal + float((shares * closes[t]).sum())
            marks.append(mark)
            cash_marks.append(cash_bal)
        if t in decide_set:
            when = str(idx[t].date())
            try:
                raw = weights_fn(history_through(view, t), pd.Timestamp(idx[t]))
            except PortfolioError:
                raise
            except Exception as e:  # noqa: BLE001 — said in the trader's terms, with the date
                raise PortfolioError(f"weights() raised {type(e).__name__}: {e or type(e).__name__} (on {when})") from e
            w, scaled = validated_weights(raw, symbols, when, allow_short=allow_short)
            decisions[t] = w
            scaled_at[t] = scaled
            pending = (t, w)

    return {
        "T": T,
        "decisions": decisions,
        "scaled": scaled_at,
        "fills": fills,
        "marks": marks,
        "cashMarks": cash_marks,
        "fillValues": fill_values,
        "credits": credits,
        "opens": opens,
        "closes": closes,
        **({"borrowPaid": borrow_paid} if allow_short else {}),
    }


# ─── What the card reports ─────────────────────────────────────────────────


def _max_drawdown(series: List[float]) -> float:
    peak = -math.inf
    worst = 0.0
    for v in series:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, 1.0 - v / peak)
    return worst


def summarize(
    ledger: Dict[str, Any],
    index: pd.DatetimeIndex,
    symbols: List[str],
    *,
    start: int,
    cash: float,
    dividends: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    marks: List[float] = ledger["marks"]
    T = ledger["T"]
    final = marks[-1]
    series = [cash] + marks
    daily = np.array([series[i] / series[i - 1] - 1.0 for i in range(1, len(series))])
    sharpe: Optional[float] = None
    vol: Optional[float] = None
    if len(daily) >= 2:
        sd = float(np.std(daily, ddof=1))
        if sd > 0 and math.isfinite(sd):
            sharpe = float(np.mean(daily)) / sd * math.sqrt(TRADING_DAYS_PER_YEAR)
            vol = sd * math.sqrt(TRADING_DAYS_PER_YEAR)
    days = (index[T - 1] - index[start]).days
    years = days / 365.25 if days > 0 else 0.0
    cagr = (final / cash) ** (1.0 / years) - 1.0 if years > 0 and final > 0 else None

    fills = ledger["fills"]
    traded_total = sum(f["traded"] / f["value"] for f in fills if f["value"] > 0)
    costs = sum(f["cost"] for f in fills)
    # Per holding period: account value at one fill's open to the next fill's
    # open (the last to the final close). For the honesty statistics only — a
    # per-period series is never shown (lib/derivedOnly.ts).
    values = list(ledger["fillValues"]) + [final]
    period_returns = [values[i + 1] / values[i] - 1.0 for i in range(len(values) - 1) if values[i] > 0]
    cash_share = [c / m for c, m in zip(ledger["cashMarks"], marks) if m > 0]

    # The benchmark: equal weight of the same symbols bought at the account's
    # first fill open, never rebalanced, no costs — and, on a run carrying
    # dividends, paid them in cash as the account is: every ex-date after the
    # buying bar, up to the last (a buyer at an ex-date's open gets nothing).
    first_fill = fills[0]["filled"] if fills else start
    o = ledger["opens"][first_fill]
    c = ledger["closes"][T - 1]
    paid_per_share = dividends[first_fill + 1 : T].sum(axis=0) if dividends is not None else 0.0
    bench = float(np.mean((c + paid_per_share) / o)) - 1.0

    rebalances = []
    for f in fills:
        w = ledger["decisions"][f["decided"]]
        rebalances.append(
            {
                "decided": str(index[f["decided"]].date()),
                "filled": str(index[f["filled"]].date()),
                "weights": {s: round(float(w[i]), 6) for i, s in enumerate(symbols) if (w[i] != 0 if "borrowPaid" in ledger else w[i] > 0)},
                "traded": bool(f["trades"]),
                "scaled": bool(ledger["scaled"].get(f["decided"], False)),
            }
        )

    return {
        "metrics": {
            "netReturnPct": final / cash - 1.0,
            "cagrPct": cagr,
            "maxDrawdownPct": -_max_drawdown(series),
            "sharpeAnnualized": sharpe,
            "volatilityAnnualized": vol,
            "finalEquity": final,
            "costsPaid": costs,
            "costsPctOfStart": costs / cash,
            "tradedTotal": traded_total,
            "turnoverPerYear": traded_total / years if years > 0 else None,
            "avgCashPct": float(np.mean(cash_share)) if cash_share else None,
            "rebalances": len(fills),
            "rebalancesTraded": sum(1 for f in fills if f["trades"]),
            "weightsScaled": sum(1 for v in ledger["scaled"].values() if v),
            "years": years,
            # Shorts allowed (D181 P11): the borrow the shorts paid, apart from the trading costs.
            **(
                {"borrowPaid": ledger["borrowPaid"], "borrowPctOfStart": ledger["borrowPaid"] / cash}
                if "borrowPaid" in ledger else {}
            ),
        },
        "benchmark": {"kind": "equal-weight buy-and-hold", "returnPct": bench},
        "rebalances": rebalances,
        "periodReturns": period_returns,
        **(
            {
                # The acknowledgement the app reads (lib/returnBasis.ts), the
                # single-symbol run's shape: aggregates only, fractions of the
                # starting account. Long only, so nothing is ever paid out.
                "dividends": {
                    "exDates": int(np.count_nonzero(dividends[start:T] > 0)),
                    "held": len(ledger["credits"]),
                    "creditedPct": sum(c for _b, c in ledger["credits"]) / cash,
                    "receivedPct": sum(c for _b, c in ledger["credits"] if c > 0) / cash,
                    "paidPct": sum(c for _b, c in ledger["credits"] if c < 0) / cash,
                }
            }
            if dividends is not None
            else {}
        ),
    }


# ─── The look-ahead probe ──────────────────────────────────────────────────


def _first_changed(a: Dict[int, np.ndarray], b: Dict[int, np.ndarray], last_decidable: int) -> Optional[int]:
    for d in sorted(set(a) | set(b)):
        if d > last_decidable:
            break
        x, y = a.get(d), b.get(d)
        if x is None or y is None or not np.allclose(x, y, rtol=0.0, atol=1e-12):
            return d
    return None


def probe_look_ahead(
    full: Dict[int, np.ndarray],
    run_prefix: Callable[[int], Dict[int, np.ndarray]],
    index: pd.DatetimeIndex,
    start: int,
) -> Dict[str, Any]:
    """Cut the window at PROBE_CUTS, re-run, and compare every decision made
    before each cut. A decision at bar d needs bar d+1 to trade, so the
    decisions compared at a cut c are those at d <= c - 2."""
    T = len(index)
    n = T - start
    cuts = sorted({start + int(math.floor(n * f)) for f in PROBE_CUTS})
    cuts = [c for c in cuts if c - start >= 2 and c < T]
    if not cuts:
        return {"outcome": "not-run", "reason": "the window is too short to cut"}
    compared = sum(1 for d in full if d <= cuts[-1] - 2)
    for c in reversed(cuts):
        shortened = run_prefix(c)
        changed = _first_changed(full, shortened, c - 2)
        if changed is None:
            continue
        again = run_prefix(c)
        if _first_changed(shortened, again, c - 2) is not None:
            return {
                "outcome": "not-run",
                "reason": "two identical runs of this code made different decisions, so a change cannot be put down to the removed bars",
            }
        return {
            "outcome": "leak",
            "firstChanged": str(index[changed].date()),
            "keptThrough": str(index[c - 1].date()),
        }
    if compared < PROBE_MIN_DECISIONS:
        return {
            "outcome": "not-run",
            "reason": f"only {compared} decision{'' if compared == 1 else 's'} came before the latest cut, and the check needs {PROBE_MIN_DECISIONS} to compare",
        }
    return {"outcome": "clean", "cuts": len(cuts), "compared": compared}


# ─── One run, end to end ───────────────────────────────────────────────────


def run_portfolio(
    frames: Dict[str, pd.DataFrame],
    make_weights_fn: Callable[[], Callable[[Dict[str, pd.DataFrame], pd.Timestamp], Any]],
    *,
    trade_from: Optional[str],
    rebalance: str,
    costs: Dict[str, Dict[str, float]],
    cash: float,
    probe: bool = True,
    dividends: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    allow_short: bool = False,
) -> Dict[str, Any]:
    """Align, run, summarize, probe. `make_weights_fn` builds the strategy fresh
    for each pass, so no state the code keeps carries from one run to the next.
    `dividends`: {symbol: [{date, amount}]} — the vendor's cash dividends per
    share, sent only when every symbol's record is whole (an empty list for a
    symbol that paid none); None, a price return."""
    symbols = list(frames.keys())
    if not (MIN_SYMBOLS <= len(symbols) <= MAX_SYMBOLS):
        raise PortfolioError(f"a portfolio holds {MIN_SYMBOLS} to {MAX_SYMBOLS} symbols; this one has {len(symbols)}")
    if rebalance not in REBALANCE_FREQUENCIES:
        raise PortfolioError(f"unknown rebalance frequency '{rebalance}' (use one of {', '.join(REBALANCE_FREQUENCIES)})")
    index, aligned, dropped = align_bars(frames)
    div = dividends_on_index(index, symbols, dividends)
    aligned = with_dividend_column(aligned, symbols, div)
    start = 0
    if trade_from:
        at = pd.Timestamp(trade_from).normalize()
        if at.tzinfo is not None:
            at = at.tz_convert(None)
        start = int(index.searchsorted(at, side="left"))
    if len(index) - start < 2:
        raise PortfolioError("fewer than 2 common bars fall inside the tested window")

    cost = np.array(
        [
            max(0.0, min(0.02, float(costs.get(s, {}).get("commission", 0.0)) / 2.0 + float(costs.get(s, {}).get("slippage", 0.0))))
            for s in symbols
        ]
    )

    # Shorts allowed: each symbol's borrow rate a year (D181 P11); None keeps the long-only engine as it was.
    borrow = (
        np.array([max(0.0, min(5.0, float(costs.get(s, {}).get("borrow", 0.0) or 0.0))) for s in symbols])
        if allow_short else None
    )

    def one_pass(end: Optional[int]) -> Dict[str, Any]:
        return run_engine(
            index, aligned, symbols, make_weights_fn(),
            start=start, rebalance=rebalance, cost_per_side=cost, cash=cash, end=end, dividends=div,
            **({"borrow": borrow} if borrow is not None else {}),
        )

    ledger = one_pass(None)
    out = summarize(ledger, index, symbols, start=start, cash=cash, dividends=div)
    out["symbols"] = symbols
    out["window"] = {"from": str(index[start].date()), "to": str(index[-1].date()), "bars": int(len(index) - start)}
    out["historyFrom"] = str(index[0].date())
    out["droppedBars"] = dropped
    out["rebalance"] = rebalance
    out["costPerSide"] = {s: float(cost[i]) for i, s in enumerate(symbols)}
    if borrow is not None:
        out["borrowPerYear"] = {s: float(borrow[i]) for i, s in enumerate(symbols)}
    out["lookAhead"] = (
        probe_look_ahead(ledger["decisions"], lambda c: one_pass(c)["decisions"], index, start)
        if probe
        else {"outcome": "not-run", "reason": "the check was not asked for"}
    )
    return out
