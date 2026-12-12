"""
Research 2: simple H1 rules (and the XGBoost pipeline on H1) vs the M5 XGBoost signal, strict out of sample.

    python -m scripts.research2 fetch      # Yahoo 1h, 730 days: EURUSD, GBPUSD, gold futures -> data/research2/
    python -m scripts.research2 xgb        # walk-forward H1 XGBoost probabilities (cached, a few minutes)
    python -m scripts.research2 tune       # every combination on 2025-01-01..2025-08-31 only; prints finalists
    python -m scripts.research2 validate   # FINALISTS (fixed below, after `tune`) once on 2025-09-01..2025-12-31
    python -m scripts.research2 forward    # CHOSEN (fixed below, after `validate`) once on 2026 + robustness symbols

Data: Dukascopy EURUSD M5 (bid) resampled to H1 for 2025; Yahoo 1h for 2026 (Yahoo EURUSD sits ~3.5 pips above
Dukascopy and its ranges are ~10% wider; a constant offset does not change any rule below).
Costs: spread on every trade, next-open fills, stop-first (tradebot/backtest/simulator.py). See docs/RESEARCH2.md.
"""
import argparse
import itertools
import json
import logging
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.backtest import load_csv, random_baseline
from tradebot.backtest.simulator import Costs, simulate, summarize
from tradebot.backtest.walkforward import resample_closed, signals_from_probs, walk_forward_probs
from tradebot.config import Config

OUT = Path("data/research2")
TUNE, VALID, FWD = ("2025-01-01", "2025-09-01"), ("2025-09-01", "2026-01-01"), ("2026-01-01", "2027-01-01")
SPREAD = {"EURUSD": 0.00012, "GBPUSD": 0.00015, "GOLD": 0.30}  # GBPUSD / gold: typical retail spreads (assumed)
YAHOO = {"EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "GOLD": "GC=F"}
EXITS = [(1.5, 1.5, 24), (2.0, 4.0, 48), (3.0, 6.0, 120)]  # sl_atr, tp_atr, max H1 bars

# ---------------------------------------------------------------- indicators and signals (decided on a candle's close)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    return (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def donchian_signal(df, n):
    """+1 when the close breaks above the previous n candles' high, -1 below their low."""
    hi, lo = df["high"].rolling(n).max().shift(), df["low"].rolling(n).min().shift()
    return pd.Series(np.where(df["close"] > hi, 1, np.where(df["close"] < lo, -1, 0)), index=df.index)


def orb_signal(df, end_hour, range_hours=(0, 7)):
    """Asian-range breakout: first H1 close outside the 00:00-06:59 UTC range, between 07:00 and end_hour UTC, once a day."""
    h, day = df.index.hour, df.index.normalize()
    in_rng = (h >= range_hours[0]) & (h < range_hours[1])
    rhi = df["high"].where(in_rng).groupby(day).transform("max")
    rlo = df["low"].where(in_rng).groupby(day).transform("min")
    window = (h >= range_hours[1]) & (h < end_hour)
    raw = pd.Series(np.where(window & (df["close"] > rhi), 1, np.where(window & (df["close"] < rlo), -1, 0)), index=df.index)
    first = (raw != 0).groupby(day).cumsum() == 1
    return raw.where(first & (raw != 0), 0).astype(int)


def ema_cross_signal(df, fast, slow):
    """+1 on the candle the fast EMA crosses above the slow one, -1 on the cross below."""
    d = np.sign(df["close"].ewm(span=fast, adjust=False).mean() - df["close"].ewm(span=slow, adjust=False).mean())
    return ((d != d.shift()) & d.shift().notna()).astype(int) * d.astype(int)


def rsi_revert_signal(df, lo, adx_max):
    """Fade extremes in a range: +1 when RSI < lo and ADX < adx_max, -1 when RSI > 100-lo and ADX < adx_max."""
    r, ranging = rsi(df["close"]), adx(df) < adx_max
    return pd.Series(np.where(ranging & (r < lo), 1, np.where(ranging & (r > 100 - lo), -1, 0)), index=df.index)


RULES = {"donchian": (donchian_signal, [{"n": 20}, {"n": 55}]),
         "orb": (orb_signal, [{"end_hour": 10}, {"end_hour": 13}]),
         "ema_cross": (ema_cross_signal, [{"fast": 10, "slow": 30}, {"fast": 20, "slow": 50}, {"fast": 50, "slow": 200}]),
         "rsi_revert": (rsi_revert_signal, [{"lo": lo, "adx_max": a} for lo in (30, 25) for a in (20, 25)])}
XGB_THRESHOLDS = [(0.60, 0.40), (0.65, 0.35)]

# Fixed after `tune` (top 3 by tuning expectancy with >= 30 trades, one per family). Not changed after `validate`.
FINALISTS = [{"family": "ema_cross", "params": {"fast": 20, "slow": 50}, "exits": (3.0, 6.0, 120)},   # tuning +0.43R, 36 trades
             {"family": "donchian", "params": {"n": 20}, "exits": (3.0, 6.0, 120)},                # +0.09R, 76
             {"family": "rsi_revert", "params": {"lo": 30, "adx_max": 25}, "exits": (1.5, 1.5, 24)}]  # +0.08R, 50
# Fixed after `validate` (best validation expectancy among FINALISTS). Not changed after `forward`.
# EMA 20/50 cross: validation +0.33R on 21 trades (random p95 +0.55R, so NOT above random); best of the three anyway.
CHOSEN = FINALISTS[0]

# ---------------------------------------------------------------- data


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    for sym, ticker in YAHOO.items():
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1h&range=730d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        d = json.load(urllib.request.urlopen(req, timeout=30))["chart"]["result"][0]
        q = d["indicators"]["quote"][0]
        df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime(d["timestamp"], unit="s"))
        df = df.dropna()
        df = df[df.index.minute == 0].iloc[:-1]  # drop Yahoo's odd-stamped ticks and the still-forming last candle
        df.to_csv(OUT / f"{sym}_H1_yahoo.csv", index_label="time")
        print(sym, len(df), df.index[0], df.index[-1])
        time.sleep(3)


def load(source, sym="EURUSD"):
    if source == "duka":
        return resample_closed(load_csv("data/EURUSD_M5.csv"), "1h")
    return load_csv(str(OUT / f"{sym}_H1_yahoo.csv"))


def xgb_probs_path(source, sym):
    return OUT / f"xgb_probs_{source}_{sym}.csv"


def compute_xgb(source, sym="EURUSD"):
    """Walk-forward H1 XGBoost with the live pipeline (H1 primary, H4 confirm, no trend frame: D1 needs ~8 months of warm-up), barrier label, 48-candle embargo."""
    from tradebot.features.features import feature_engineering_pipeline
    Config.TARGET_MODE = "barrier"
    h1 = load(source, sym)
    feats = feature_engineering_pipeline(h1, resample_closed(h1, "4h"), None, symbol=sym)
    probs = walk_forward_probs(feats, 2000, 250, Config.TARGET_HORIZON)
    pd.DataFrame({"prob": probs}).to_csv(xgb_probs_path(source, sym), index_label="time")
    print(source, sym, int(probs.notna().sum()), "probabilities from", probs.first_valid_index())


def signal_for(setup, df, source, sym="EURUSD"):
    if setup["family"] == "xgb_h1":
        p = pd.read_csv(xgb_probs_path(source, sym), index_col="time", parse_dates=True)["prob"].reindex(df.index)
        return signals_from_probs(p, *setup["params"]["thresholds"])
    fn, _ = RULES[setup["family"]]
    return fn(df, **setup["params"])


def evaluate(setup, df, source, window, sym="EURUSD", baseline_runs=200):
    """Signals only in [start, end); trades still open at `end` are cut there."""
    start, end = window
    sig = signal_for(setup, df, source, sym)
    a = atr(df)
    px = df[(df.index >= start) & (df.index < end)]
    sig = sig.reindex(px.index).fillna(0)
    sl, tp, bars = setup["exits"]
    costs = Costs(SPREAD[sym])
    res = summarize(simulate(px, sig, a, costs, sl, tp, bars))
    res["from"], res["to"] = str(px.index.min()), str(px.index.max())
    if baseline_runs and res.get("trades"):
        base = random_baseline(px, sig, a, costs, sl, tp, bars, baseline_runs)
        res["random_R_mean"], res["random_R_p95"] = round(float(base.mean()), 4), round(float(np.percentile(base, 95)), 4)
    return res


def all_setups():
    for fam, (_, grid) in RULES.items():
        for params, ex in itertools.product(grid, EXITS):
            yield {"family": fam, "params": params, "exits": ex}
    for th, ex in itertools.product(XGB_THRESHOLDS, EXITS):
        yield {"family": "xgb_h1", "params": {"thresholds": th}, "exits": ex}


KEYS = ("trades", "win_rate", "expectancy_R", "profit_factor", "total_R", "max_drawdown_R", "random_R_mean", "random_R_p95")


def tune():
    df = load("duka")
    rows = [{**s, **{k: evaluate(s, df, "duka", TUNE, baseline_runs=0).get(k) for k in KEYS[:6]}} for s in all_setups()]
    t = pd.DataFrame(rows).sort_values("expectancy_R", ascending=False)
    t.to_csv(OUT / "tuning.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(t)} combinations, tuning only {TUNE}")
    print(t.to_string(index=False))
    pick = t[t["trades"] >= 30].drop_duplicates("family").head(3)
    print("\nFinalists (top 3 by tuning expectancy, >= 30 trades, one per family):")
    print(pick.to_string(index=False))


def validate():
    df = load("duka")
    out = [{"setup": s, "tuning": evaluate(s, df, "duka", TUNE), "validation": evaluate(s, df, "duka", VALID)} for s in FINALISTS]
    (OUT / "validation.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


def forward():
    out = {"setup": CHOSEN, "EURUSD_2026": evaluate(CHOSEN, load("yahoo", "EURUSD"), "yahoo", FWD, "EURUSD")}
    # robustness, same rules and exits, no re-tuning: other symbols on Yahoo, 2025 (all of it) and 2026
    for sym in ("GBPUSD", "GOLD"):
        if CHOSEN["family"] == "xgb_h1":
            continue  # would need its own walk-forward run per symbol
        df = load("yahoo", sym)
        out[f"{sym}_2025"] = evaluate(CHOSEN, df, "yahoo", ("2025-01-01", "2026-01-01"), sym)
        out[f"{sym}_2026"] = evaluate(CHOSEN, df, "yahoo", FWD, sym)
    (OUT / "forward.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["fetch", "xgb", "tune", "validate", "forward"])
    a = p.parse_args()
    logging.disable(logging.INFO)
    warnings.filterwarnings("ignore")
    {"fetch": fetch, "xgb": lambda: [compute_xgb("duka"), compute_xgb("yahoo")], "tune": tune,
     "validate": validate, "forward": forward}[a.step]()
