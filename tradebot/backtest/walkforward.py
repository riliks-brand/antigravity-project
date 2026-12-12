"""
Walk-forward signals: retrain on the past, predict only the following unseen block, roll forward.

This mirrors how the live bot trains (same features, same XGBoost settings, same calibration and the
same BUY/SELL probability thresholds) so the backtest measures the bot's model, not a cleaner cousin.
It covers the XGBoost signal only: the ensemble's RF vote, news filter and smart exit are not replayed.
"""
import logging

import numpy as np
import pandas as pd

from tradebot.config import Config
from tradebot.features.features import feature_engineering_pipeline
from tradebot.models.xgb_model import build_xgb_classifier, calibrate_model, engineer_lagged_features, prepare_tabular_data

logger = logging.getLogger("Backtest")


def resample_closed(m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Higher-timeframe candles stamped with their open time, like MT5 serves them."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "tick_volume" in m5.columns:
        agg["tick_volume"] = "sum"
    return m5.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["close"])


def build_features(m5: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """The live pipeline's features for every M5 candle (before lags, which training adds itself), plus Target."""
    return feature_engineering_pipeline(m5, resample_closed(m5, "15min"), resample_closed(m5, "1h"), symbol=symbol)


def fit_model(train: pd.DataFrame, symbol: str = "BACKTEST"):
    """The live training recipe on one block: (calibrated model, scaler, selected feature names)."""
    X_tr, X_cal, X_te, y_tr, y_cal, y_te, scaler, selected = prepare_tabular_data(train)
    spw = min((y_tr == 0).sum() / max((y_tr == 1).sum(), 1), 1.2)  # same cap as XGBModel.train
    model = build_xgb_classifier(spw)
    model.fit(X_tr, y_tr, verbose=False)  # live trains on the first 60% and calibrates on the next 20%
    return calibrate_model(model, X_cal, y_cal, symbol=symbol), scaler, selected


def walk_forward_probs(feats: pd.DataFrame, train_bars: int, test_bars: int, embargo: int) -> pd.Series:
    """
    BUY probability per candle, each from a model that never saw that candle or anything after it.
    `embargo` candles are skipped between a training block and its test block, because a training
    row's label looks `embargo` candles ahead.
    """
    inputs = engineer_lagged_features(feats).drop(columns="Target")  # what the live bot feeds the model
    probs = pd.Series(np.nan, index=feats.index)
    start = train_bars + embargo
    while start < len(feats):
        train = feats.iloc[start - embargo - train_bars:start - embargo]
        test = feats.iloc[start:start + test_bars]
        try:
            model, scaler, selected = fit_model(train)
        except ValueError as e:
            logger.warning("[Backtest] skipping block at %s: %s", test.index[0], e)
            start += test_bars
            continue
        X = inputs.loc[test.index].reindex(columns=selected).fillna(0).to_numpy()  # live predict also fills with 0
        probs.iloc[start:start + test_bars] = model.predict_proba(scaler.transform(X))[:, 1]
        logger.info("[Backtest] block %s → %s done", test.index[0], test.index[-1])
        start += test_bars
    return probs


def signals_from_probs(probs: pd.Series, buy: float = None, sell: float = None) -> pd.Series:
    buy = Config.PROB_THRESHOLD_BUY if buy is None else buy
    sell = Config.PROB_THRESHOLD_SELL if sell is None else sell
    return pd.Series(np.where(probs >= buy, 1, np.where(probs <= sell, -1, 0)), index=probs.index).where(probs.notna(), 0)
