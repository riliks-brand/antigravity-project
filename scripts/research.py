"""
Strategy research on EURUSD M5: walk-forward probabilities once per model variant, then a small sweep of
thresholds / exits / filters on the TUNING period only, then one evaluation of the chosen setup on the HOLDOUT.

    # 1. walk-forward probabilities per label variant (slow, minutes; cached in data/research/)
    python -m scripts.research probs --label percentile
    python -m scripts.research probs --label barrier
    # 2. sweep on 2025-01-01..2025-08-31 only (fast)
    python -m scripts.research sweep
    # 3. the chosen setup (CHOSEN below): tuning and holdout results
    python -m scripts.research final

Every probability comes from a model trained only on candles before it (walkforward.py). The sweep never
reads a candle at or after HOLDOUT_START. See docs/RESEARCH.md.
"""
import argparse
import itertools
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.backtest import load_csv, random_baseline
from tradebot.backtest.filters import trade_filter
from tradebot.backtest.simulator import Costs, simulate, summarize
from tradebot.backtest.walkforward import build_features, signals_from_probs, walk_forward_probs
from tradebot.config import Config

CSV = "data/EURUSD_M5_partial.csv"
OUT = Path("data/research")
SPREAD = 0.00012
TUNE_START, HOLDOUT_START, HOLDOUT_END = "2025-01-01", "2025-09-01", "2026-01-01"
EMBARGO = {"percentile": 6, "barrier": Config.TARGET_HORIZON}

# Two sweep stages, both on the tuning period only. Stage 2 was added after stage 1 found nothing: a shorter
# training window (more tuning months), a wider exit and a minimum-ATR filter (spread is ~0.14R at 2 ATR stops).
STAGES = {
    1: {"label": ["percentile", "barrier"],
        "thresholds": [(0.56, 0.44), (0.60, 0.40), (0.65, 0.35)],
        "exits": [(3.0, 4.5, 48), (2.0, 2.0, 48), (1.5, 3.0, 48)],   # sl_atr, tp_atr, max_bars
        "session": [False, True], "trend": [False, True], "min_atr": [0.0]},
    2: {"label": ["percentile_t10000", "barrier_t10000"],
        "thresholds": [(0.56, 0.44), (0.60, 0.40), (0.65, 0.35)],
        "exits": [(3.0, 4.5, 48), (2.0, 2.0, 48), (1.5, 3.0, 48), (4.0, 4.0, 96)],
        "session": [False, True], "trend": [False], "min_atr": [0.0, 0.0005]},
}
# The setup picked from the sweep (filled in after `sweep`, never changed after `final` was run).
# Stage-2 best on the tuning period: 79 trades, 61% wins, +0.20R. Picked before the holdout was ever evaluated.
CHOSEN = {"label": "barrier_t10000", "thresholds": (0.65, 0.35), "exits": (4.0, 4.0, Config.MAX_HOLD_BARS), "session": False,
          "trend": False, "min_atr": 0.0005}


def probs_path(label):
    return OUT / f"EURUSD_probs_{label}.csv"  # label may carry a "_t10000"-style train-window suffix


def compute_probs(label, train_bars):
    Config.TARGET_MODE = label
    ohlc = load_csv(CSV)
    feats = build_features(ohlc, "EURUSD")
    probs = walk_forward_probs(feats, train_bars, 2000, EMBARGO[label])
    OUT.mkdir(parents=True, exist_ok=True)
    label = label if train_bars == 20000 else f"{label}_t{train_bars}"
    feats[["ATR", "H1_trend"]].assign(prob=probs).to_csv(probs_path(label), index_label="time")
    print(f"{label}: {int(probs.notna().sum())} candles with a probability, {probs.first_valid_index()} → {probs.last_valid_index()}")


def evaluate(ohlc, saved, setup, start, end, baseline_runs=0):
    """Signals only on candles in [start, end); trades still open at `end` are cut there too."""
    buy, sell = setup["thresholds"]
    sl, tp, bars = setup["exits"]
    sig = signals_from_probs(saved["prob"], buy, sell)
    sig = sig * trade_filter(saved.index, sig, saved["H1_trend"], setup["session"], setup["trend"],
                             saved["ATR"], setup.get("min_atr", 0.0))
    window = (saved.index >= start) & (saved.index < end)
    sig = sig.where(window, 0)
    px = ohlc[(ohlc.index >= start) & (ohlc.index < end)]
    costs = Costs(SPREAD)
    res = summarize(simulate(px, sig, saved["ATR"], costs, sl, tp, bars))
    res["tested_from"] = str(saved.index[window & saved["prob"].notna().to_numpy()].min())
    if baseline_runs and res.get("trades"):
        base = random_baseline(px, sig.reindex(px.index).fillna(0), saved["ATR"], costs, sl, tp, bars, baseline_runs)
        res["random_R_mean"], res["random_R_p95"] = round(float(base.mean()), 4), round(float(np.percentile(base, 95)), 4)
    return res


def load_saved(label):
    return pd.read_csv(probs_path(label), index_col="time", parse_dates=True)


def sweep(stage):
    grid = STAGES[stage]
    ohlc = load_csv(CSV)
    rows = []
    for label in grid["label"]:
        saved = load_saved(label)
        for th, ex, se, tr, ma in itertools.product(*(grid[k] for k in ("thresholds", "exits", "session", "trend", "min_atr"))):
            setup = {"label": label, "thresholds": th, "exits": ex, "session": se, "trend": tr, "min_atr": ma}
            r = evaluate(ohlc, saved, setup, TUNE_START, HOLDOUT_START)
            rows.append({**setup, **{k: r.get(k) for k in ("trades", "win_rate", "expectancy_R", "profit_factor", "total_R", "max_drawdown_R")}})
    df = pd.DataFrame(rows).sort_values("expectancy_R", ascending=False)
    df.to_csv(OUT / f"sweep_tuning_stage{stage}.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(df)} combinations, tuning period only ({TUNE_START}..{HOLDOUT_START})")
    print(df.head(20).to_string(index=False))


def final():
    ohlc = load_csv(CSV)
    saved = load_saved(CHOSEN["label"])
    out = {"setup": CHOSEN,
           "tuning": evaluate(ohlc, saved, CHOSEN, TUNE_START, HOLDOUT_START, 200),
           "holdout": evaluate(ohlc, saved, CHOSEN, HOLDOUT_START, HOLDOUT_END, 200),
           "holdout_data_ends": str(ohlc.index.max())}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["probs", "sweep", "final"])
    p.add_argument("--label", choices=list(EMBARGO), default="percentile")
    p.add_argument("--train-bars", type=int, default=20000)
    p.add_argument("--stage", type=int, choices=list(STAGES), default=1)
    a = p.parse_args()
    logging.disable(logging.INFO)
    warnings.filterwarnings("ignore")
    {"probs": lambda: compute_probs(a.label, a.train_bars), "sweep": lambda: sweep(a.stage), "final": final}[a.step]()
