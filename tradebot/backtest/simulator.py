"""
Bar-by-bar trade simulation that charges what a real account pays.

Rules, chosen so the result can only be worse than reality, never better:
- A signal is decided on a candle's close and filled at the NEXT candle's open.
- MT5 candles are bid prices. A buy fills at ask (open + spread) and exits at bid; a sell fills at bid
  and exits at ask (bid + spread), so the spread is paid on every trade.
- Commission is charged per trade, in price units.
- If one candle touches both stop loss and take profit, the stop loss is assumed to have hit first.
- One position at a time; a trade still open after `max_bars` closes at that candle's close.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Costs:
    spread: float          # price units, e.g. 0.00012 for 1.2 pips on EURUSD
    commission: float = 0.0  # price units per round trip


def simulate(ohlc: pd.DataFrame, signal: pd.Series, atr: pd.Series, costs: Costs,
             sl_atr: float, tp_atr: float, max_bars: int) -> pd.DataFrame:
    """
    ohlc: bid candles indexed by open time. signal: +1 buy / -1 sell / 0 per candle, decided at its close.
    Returns one row per trade with its result in price units and in R (multiples of the risk taken).
    """
    o, h, l, c = (ohlc[k].to_numpy() for k in ("open", "high", "low", "close"))
    sig = signal.reindex(ohlc.index).fillna(0).to_numpy()
    atr_v = atr.reindex(ohlc.index).to_numpy()
    s = costs.spread
    trades, i, n = [], 0, len(ohlc)

    while i < n - 1:
        side = sig[i]
        if side == 0 or not np.isfinite(atr_v[i]) or atr_v[i] <= 0:
            i += 1
            continue
        e = i + 1                                   # fill on the next candle's open
        entry = o[e] + s if side > 0 else o[e]
        risk = sl_atr * atr_v[i]
        sl = entry - side * risk
        tp = entry + side * tp_atr * atr_v[i]
        exit_price, reason, j = None, "time", e
        for j in range(e, min(e + max_bars, n)):
            # prices the position can actually be closed at on this candle
            lo, hi = (l[j], h[j]) if side > 0 else (l[j] + s, h[j] + s)
            hit_sl = lo <= sl if side > 0 else hi >= sl
            hit_tp = hi >= tp if side > 0 else lo <= tp
            if hit_sl:                              # also when both hit: assume the worse one
                exit_price, reason = sl, "sl"
                break
            if hit_tp:
                exit_price, reason = tp, "tp"
                break
        if exit_price is None:
            exit_price = c[j] if side > 0 else c[j] + s
        pnl = side * (exit_price - entry) - costs.commission
        trades.append({"entry_time": ohlc.index[e], "exit_time": ohlc.index[j], "side": int(side),
                       "entry": entry, "exit": exit_price, "reason": reason, "pnl": pnl, "r": pnl / risk})
        i = j + 1                                   # flat again only after this trade closes
    return pd.DataFrame(trades)


def summarize(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    r = trades["r"]
    wins, losses = r[r > 0], r[r <= 0]
    equity = r.cumsum()
    return {
        "trades": len(r),
        "win_rate": round(float((r > 0).mean()), 4),
        "avg_win_R": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_R": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "expectancy_R": round(float(r.mean()), 4),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if losses.sum() < 0 else float("inf"),
        "total_R": round(float(r.sum()), 2),
        "max_drawdown_R": round(float((equity.cummax() - equity).max()), 2),
        "buys": int((trades["side"] > 0).sum()),
        "sells": int((trades["side"] < 0).sum()),
    }
