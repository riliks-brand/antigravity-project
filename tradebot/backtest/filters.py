"""Trade filters shared by the backtest/research and the live signal step, so both apply them the same way."""
import numpy as np
import pandas as pd

from tradebot.config import Config


def in_main_sessions(hour) -> np.ndarray:
    """London open to New York close (Config.SESSION_LONDON start .. Config.SESSION_NY end), candle hour."""
    hour = np.asarray(hour)
    return (hour >= Config.SESSION_LONDON[0]) & (hour < Config.SESSION_NY[1])


def with_h1_trend(direction, h1_trend) -> np.ndarray:
    """True where the trade direction (+1 buy / -1 sell) agrees with H1_trend (+1 / -1)."""
    return np.asarray(direction) == np.asarray(h1_trend)


def trade_filter(index: pd.DatetimeIndex, signal: pd.Series, h1_trend: pd.Series, session: bool, trend: bool,
                 atr: pd.Series = None, min_atr: float = 0.0) -> pd.Series:
    """1 where a signal may be taken, 0 where a filter blocks it."""
    ok = np.ones(len(index), dtype=bool)
    if min_atr > 0:
        ok &= atr.reindex(index).to_numpy() >= min_atr
    if session:
        ok &= in_main_sessions(index.hour)
    if trend:
        ok &= with_h1_trend(signal.reindex(index).to_numpy(), h1_trend.reindex(index).to_numpy())
    return pd.Series(ok.astype(int), index=index)


def research_gate_reason(symbol: str, direction: str, xgb_prob, atr) -> str:
    """
    Live counterpart of the research setup (docs/RESEARCH.md): the raw XGB probability must clear
    PROB_THRESHOLD_BUY/SELL and ATR must reach MIN_ATR_TO_TRADE for the symbol. '' when the trade may go.
    """
    reasons = []
    if xgb_prob is not None:
        if direction == "BUY" and xgb_prob < Config.PROB_THRESHOLD_BUY:
            reasons.append(f"XGB {xgb_prob:.3f} < {Config.PROB_THRESHOLD_BUY}")
        if direction == "SELL" and xgb_prob > Config.PROB_THRESHOLD_SELL:
            reasons.append(f"XGB {xgb_prob:.3f} > {Config.PROB_THRESHOLD_SELL}")
    min_atr = Config.MIN_ATR_TO_TRADE.get(symbol, 0.0)
    if min_atr and not (atr >= min_atr):  # NaN ATR blocks too
        reasons.append(f"ATR {atr} < {min_atr}")
    return " | ".join(reasons)
