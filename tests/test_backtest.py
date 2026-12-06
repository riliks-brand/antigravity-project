"""The backtester must charge real costs and never resolve a candle in the trader's favour."""
import numpy as np
import pandas as pd

from tradebot.backtest.simulator import Costs, simulate, summarize

IDX = pd.date_range("2026-01-05 10:00", periods=4, freq="5min")


def _run(rows, side, spread=0.0, sl=1.0, tp=1.0, max_bars=10):
    ohlc = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=IDX[:len(rows)])
    signal = pd.Series([side] + [0] * (len(rows) - 1), index=ohlc.index)
    atr = pd.Series(1.0, index=ohlc.index)
    return simulate(ohlc, signal, atr, Costs(spread), sl, tp, max_bars)


def test_fills_on_next_open_and_pays_spread():
    t = _run([(100, 100, 100, 100), (100, 102, 99.5, 101), (101, 101, 101, 101)], side=1, spread=0.1)
    assert t.iloc[0]["entry"] == 100.1           # next candle's open + spread (buy at ask)
    assert t.iloc[0]["reason"] == "tp" and np.isclose(t.iloc[0]["pnl"], 1.0)


def test_candle_touching_both_levels_counts_as_loss():
    t = _run([(100, 100, 100, 100), (100, 102, 98, 100)], side=1)
    assert t.iloc[0]["reason"] == "sl" and np.isclose(t.iloc[0]["r"], -1.0)


def test_sell_exits_at_ask():
    # bid low 98.95 → ask low 99.05: a 1.0 take-profit from a 100 bid entry is NOT reached
    t = _run([(100, 100, 100, 100), (100, 100.2, 98.95, 99.5)], side=-1, spread=0.1, max_bars=1)
    assert t.iloc[0]["reason"] == "time" and np.isclose(t.iloc[0]["exit"], 99.6)


def test_random_entries_lose_the_spread():
    rng = np.random.default_rng(3)
    n = 20000
    c = 100 + np.cumsum(rng.normal(0, 0.05, n))
    o = np.r_[c[0], c[:-1]]
    ohlc = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.02, "low": np.minimum(o, c) - 0.02, "close": c},
                        index=pd.date_range("2026-01-05", periods=n, freq="5min"))
    signal = pd.Series(rng.choice([-1, 0, 0, 0, 1], size=n), index=ohlc.index)
    s = summarize(simulate(ohlc, signal, pd.Series(0.1, index=ohlc.index), Costs(spread=0.02), 1.5, 1.5, 24))
    assert s["trades"] > 500 and s["expectancy_R"] < 0
