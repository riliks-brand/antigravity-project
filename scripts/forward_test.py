"""
Forward test: the live model file, exactly as the bot loads and uses it, on candles that came after its training data.
No retraining. Same gate (Config thresholds + ATR floor), exits (SL/TP ATR, MAX_HOLD_BARS) and costs as the backtest.

    python -m scripts.forward_test --csv data/EURUSD_M5_yahoo60d.csv --symbol EURUSD --spread 0.00012

Loads artifacts/xgb_*_{SYMBOL}.joblib: run it only on model files this project trained (pickles can run code).
"""
import argparse
import json
import logging

import numpy as np
from joblib import load

from scripts.backtest import load_csv, random_baseline
from tradebot.backtest.simulator import Costs, simulate, summarize
from tradebot.backtest.walkforward import build_features, signals_from_probs
from tradebot.config import Config
from tradebot.models.model_registry import _xgb_feat_path, _xgb_path, _xgb_scaler_path
from tradebot.models.xgb_model import engineer_lagged_features


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--symbol", required=True)
    p.add_argument("--spread", type=float, required=True)
    a = p.parse_args(argv)
    logging.disable(logging.INFO)

    model, scaler, cols = (load(f(a.symbol)) for f in (_xgb_path, _xgb_scaler_path, _xgb_feat_path))
    ohlc = load_csv(a.csv)
    feats = build_features(ohlc, a.symbol)
    X = engineer_lagged_features(feats).drop(columns="Target").reindex(columns=cols).fillna(0)  # live fills with 0 too
    probs = feats["ATR"] * np.nan
    probs[:] = model.predict_proba(scaler.transform(X.to_numpy()))[:, 1]
    signal = signals_from_probs(probs)
    signal[feats["ATR"] < Config.MIN_ATR_TO_TRADE.get(a.symbol, 0.0)] = 0  # the live research gate's ATR floor
    sl, tp = (Config.MICRO_SL_ATR_MULT, Config.MICRO_TP1_ATR_MULT) if Config.MICRO_ACCOUNT_MODE else (Config.SL_ATR_MULT, Config.TP1_ATR_MULT)
    costs = Costs(a.spread)
    trades = simulate(ohlc, signal, feats["ATR"], costs, sl, tp, Config.MAX_HOLD_BARS)
    base = random_baseline(ohlc, signal, feats["ATR"], costs, sl, tp, Config.MAX_HOLD_BARS, 200)
    report = {"symbol": a.symbol, "from": str(feats.index[0]), "to": str(feats.index[-1]), "candles": len(feats),
              "signals": int((signal != 0).sum()), "model": summarize(trades),
              "random_entries": {"mean": round(float(base.mean()), 4), "p95": round(float(np.percentile(base, 95)), 4)} if len(base) else {}}
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
