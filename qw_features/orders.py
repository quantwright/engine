"""
A stop or target stated as a distance from the ENTRY, measured from the fill.

Rounds 87-88 (r88 P1, NVDA 15m): "a 2% stop" was written
`self.buy(sl=self.data.Close[-1] * 0.98)`. backtesting.py needs an absolute
level when the order is placed, so on the entry bar the stop sat 2% below the
SIGNAL bar's close, and the strategy re-anchored it to the fill only from the
next bar. On a gap that bar decided the trade: an entry that opened 2.64% above
the signal close was stopped 4.56% below its fill and recorded as -1R; one that
opened 6.1% below it had its stop ABOVE the fill and was stopped at the open.

    from qw_features.orders import from_fill
    self.buy(sl=from_fill(0.02), tp=from_fill(0.04))

places the stop 2% and the target 4% from the price the order actually fills
at, on the entry bar too: the engine (python-backtester/server.py
`_fill_anchored_strategy`) sets the levels when the order fills. The side is
the order's: a long's stop below its fill and target above, a short's the
mirror. A stop at a level the strategy computed itself — a range low, an ATR
distance from the signal bar — is passed as that number, unchanged.
"""
from __future__ import annotations


class FromFill:
    """A distance from the fill, as a fraction of the fill price (0.02 = 2%)."""

    __slots__ = ("frac",)

    def __init__(self, frac: float) -> None:
        f = float(frac)
        if not (0.0 < f < 1.0):
            raise ValueError(
                f"from_fill({frac!r}): the distance is a fraction of the fill price, "
                "between 0 and 1 (0.02 is 2%)"
            )
        self.frac = f

    def __repr__(self) -> str:
        return f"from_fill({self.frac!r})"


def from_fill(frac: float) -> FromFill:
    """A stop or target `frac` of the fill price away from the fill (0.02 = 2%)."""
    return FromFill(frac)
