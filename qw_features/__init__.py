"""
QuantWright feature library — pure-pandas helpers importable from
notebook cells (RE-1) and from strategy classes (future scope).

Currently exposes:
    qw_features.technical    RSI, ATR, SMA, EMA, Bollinger Bands,
                             zscore, volume_zscore, pct_rank, session_flag
    qw_features.regime       vix_regime, trend_regime, volatility_regime,
                             drawdown_regime
    qw_features.ict          ICT "smart money" primitives: swing_points,
                             fair_value_gaps, order_blocks, liquidity_sweeps,
                             market_structure, in_killzone, session

Deferred (require external data sources the sandbox can't reach today):
    qw_features.fundamentals — needs the SQLite fundamentals table mounted
                                into the sidecar container
    qw_features.factors      — needs Ken French's daily CSV pre-fetched
                                and packaged with the sidecar build
"""
from . import technical  # noqa: F401
from . import regime  # noqa: F401
from . import ict  # noqa: F401
