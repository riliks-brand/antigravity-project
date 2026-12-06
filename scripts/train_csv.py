"""
Retrain one symbol's XGBoost model from a CSV, no MT5 needed (works on macOS).

    python -m scripts.fetch_dukascopy --symbol EURUSD --start 2025-01-01 --end 2025-12-31
    python -m scripts.train_csv --csv data/EURUSD_M5.csv --symbol EURUSD

Same features and recipe the backtest measured (tradebot.backtest.walkforward.fit_model), trained on the
latest --bars candles, saved where ModelRegistry loads it (artifacts/xgb_*_{SYMBOL}.joblib).
"""
import argparse
import logging

from joblib import dump

from scripts.backtest import load_csv
from tradebot.backtest.walkforward import build_features, fit_model
from tradebot.models.model_registry import _xgb_feat_path, _xgb_path, _xgb_scaler_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--symbol", required=True)
    p.add_argument("--bars", type=int, default=20000, help="train on the latest N M5 candles (the backtest's window)")
    a = p.parse_args(argv)
    logging.disable(logging.INFO)

    feats = build_features(load_csv(a.csv), a.symbol).iloc[-a.bars:]
    model, scaler, selected = fit_model(feats, a.symbol)
    for obj, path in ((model, _xgb_path(a.symbol)), (scaler, _xgb_scaler_path(a.symbol)), (list(selected), _xgb_feat_path(a.symbol))):
        dump(obj, path)
    print(f"{a.symbol}: trained on {len(feats)} candles {feats.index[0]} → {feats.index[-1]}, {len(selected)} features, saved to {_xgb_path(a.symbol)}")


if __name__ == "__main__":
    main()
