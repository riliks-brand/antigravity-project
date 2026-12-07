"""
Honest backtest of the bot's XGBoost signal on M5 history, with costs, against a random-entry baseline.

    # history from a CSV (MT5 export or any file with time, open, high, low, close)
    python -m scripts.backtest --csv data/EURUSD_M5.csv --symbol EURUSD --spread 0.00012

    # or straight from the MT5 terminal (Windows, terminal open and logged in)
    python -m scripts.backtest --mt5 100000 --symbol EURUSD --spread 0.00012

The verdict line is the point: the model only has an edge if its expectancy after costs is above zero
AND above what random entries with the same exits score.
"""
import argparse
import json
import logging
import sys

import numpy as np
import pandas as pd

from tradebot.backtest.filters import trade_filter
from tradebot.backtest.simulator import Costs, simulate, summarize
from tradebot.backtest.walkforward import build_features, signals_from_probs, walk_forward_probs
from tradebot.config import Config


def load_csv(path: str) -> pd.DataFrame:
    """Accepts MT5's own export (<DATE> <TIME> <OPEN>…, tab separated) or a plain time,open,high,low,close CSV."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip("<>").lower() for c in df.columns]
    if "date" in df.columns and "time" in df.columns:
        df["time"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
    elif pd.api.types.is_numeric_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"], unit="s")
    else:
        df["time"] = pd.to_datetime(df["time"])
    if "tickvol" in df.columns:
        df = df.rename(columns={"tickvol": "tick_volume"})
    return df.set_index("time").sort_index()[[c for c in ("open", "high", "low", "close", "tick_volume") if c in df.columns]]


def load_mt5(symbol: str, bars: int) -> pd.DataFrame:
    import MetaTrader5 as mt5
    from tradebot.execution.mt5_engine import connect_to_exness
    connect_to_exness()
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, bars)
    if rates is None or len(rates) == 0:
        sys.exit(f"MT5 returned no candles for {symbol}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")[["open", "high", "low", "close", "tick_volume"]]


def random_baseline(ohlc, signal, atr, costs, sl_atr, tp_atr, max_bars, runs, seed=0):
    """Same candles to act on, coin-flip direction: what the exits and costs give with no skill at all."""
    rng = np.random.default_rng(seed)
    active = signal != 0
    out = []
    for _ in range(runs):
        flips = pd.Series(0, index=signal.index)
        flips[active] = rng.choice([-1, 1], size=int(active.sum()))
        t = simulate(ohlc, flips, atr, costs, sl_atr, tp_atr, max_bars)
        out.append(t["r"].mean() if len(t) else 0.0)
    return np.array(out)


def main(argv=None):
    micro = Config.MICRO_ACCOUNT_MODE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv")
    src.add_argument("--mt5", type=int, metavar="BARS")
    p.add_argument("--symbol", required=True)
    p.add_argument("--spread", type=float, required=True, help="typical spread in price units (EURUSD 1.2 pips = 0.00012)")
    p.add_argument("--commission", type=float, default=0.0, help="round-trip commission in price units")
    p.add_argument("--sl-atr", type=float, default=Config.MICRO_SL_ATR_MULT if micro else Config.SL_ATR_MULT)
    p.add_argument("--tp-atr", type=float, default=Config.MICRO_TP1_ATR_MULT if micro else Config.TP1_ATR_MULT)
    p.add_argument("--max-bars", type=int, default=Config.MAX_HOLD_BARS, help="close a trade after this many M5 candles")
    p.add_argument("--train-bars", type=int, default=10000)
    p.add_argument("--test-bars", type=int, default=2000)
    p.add_argument("--embargo", type=int, default=Config.TARGET_HORIZON if Config.TARGET_MODE == "barrier" else 6,
                   help="candles the training label looks ahead")
    p.add_argument("--baseline-runs", type=int, default=200)
    p.add_argument("--trades-out", help="write every simulated trade to this CSV")
    a = p.parse_args(argv)
    logging.disable(logging.INFO)  # the pipeline logs every step; only warnings matter here

    ohlc = load_csv(a.csv) if a.csv else load_mt5(a.symbol, a.mt5)
    feats = build_features(ohlc, a.symbol)
    probs = walk_forward_probs(feats, a.train_bars, a.test_bars, a.embargo)
    signal = signals_from_probs(probs)
    signal = signal * trade_filter(signal.index, signal, feats["H1_trend"], False, False,
                                   feats["ATR"], Config.MIN_ATR_TO_TRADE.get(a.symbol, 0.0))  # same gate as live
    tested = probs.notna()
    costs = Costs(a.spread, a.commission)
    trades = simulate(ohlc, signal, feats["ATR"], costs, a.sl_atr, a.tp_atr, a.max_bars)
    model = summarize(trades)
    base = random_baseline(ohlc, signal, feats["ATR"], costs, a.sl_atr, a.tp_atr, a.max_bars, a.baseline_runs)

    report = {
        "symbol": a.symbol,
        "tested_from": str(probs[tested].index.min()), "tested_to": str(probs[tested].index.max()),
        "settings": {k: getattr(a, k) for k in ("spread", "commission", "sl_atr", "tp_atr", "max_bars", "train_bars", "test_bars", "embargo")},
        "model": model,
        "random_entries": {"expectancy_R_mean": round(float(base.mean()), 4),
                           "expectancy_R_p95": round(float(np.percentile(base, 95)), 4)} if len(base) else {},
    }
    if a.trades_out:
        trades.to_csv(a.trades_out, index=False)
    print(json.dumps(report, indent=2, default=str))

    if not model.get("trades"):
        print("\nVERDICT: no trades — not enough history for one training window, or every probability sat between the thresholds.")
        return report
    beats_random = model["expectancy_R"] > report["random_entries"]["expectancy_R_p95"]
    if model["expectancy_R"] > 0 and beats_random:
        verdict = "EDGE: positive after costs and better than 95% of random-entry runs. Confirm on another symbol and period before risking money."
    elif model["expectancy_R"] > 0:
        verdict = "NO PROVEN EDGE: positive, but random entries with the same exits do as well — the result is luck or the exits, not the model."
    else:
        verdict = "NO EDGE: loses money after costs."
    print(f"\nVERDICT: {verdict}")
    return report


if __name__ == "__main__":
    main()
