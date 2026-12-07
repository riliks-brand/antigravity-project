import numpy as np
import pandas as pd

from tradebot.backtest.filters import in_main_sessions, trade_filter, with_h1_trend
from tradebot.features.features import barrier_target


def test_session_window_is_london_open_to_ny_close():
    assert list(in_main_sessions([6, 7, 15, 21, 22, 23])) == [False, True, True, True, False, False]


def test_trend_filter_keeps_only_aligned_trades():
    assert list(with_h1_trend([1, 1, -1, -1], [1, -1, -1, 1])) == [True, False, True, False]


def test_trade_filter_combines_both():
    idx = pd.date_range("2025-01-06 05:00", periods=4, freq="2h")  # hours 5, 7, 9, 11
    sig = pd.Series([1, 1, 1, -1], index=idx)
    trend = pd.Series([1, -1, 1, -1], index=idx)
    assert list(trade_filter(idx, sig, trend, session=True, trend=True)) == [0, 0, 1, 1]
    assert list(trade_filter(idx, sig, trend, session=False, trend=False)) == [1, 1, 1, 1]


def test_barrier_target_labels_first_barrier_touched():
    df = pd.DataFrame({"close": [1.0, 1.0, 1.0, 1.0, 1.0], "ATR": [1.0] * 5,
                       "high": [1.0, 1.5, 3.5, 1.0, 1.0], "low": [1.0, 0.5, 1.0, -1.5, 1.0]})
    t = barrier_target(df, k=2.0, horizon=3)
    assert t[0] == 1  # +2 touched on bar 2, before -2 on bar 3
    assert t[1] == 1 and t[2] == 0  # row1: up 3.0 hit at bar 2; row2: down -1.0 hit at bar 3
    assert np.isnan(t[4])


def test_research_gate(monkeypatch):
    from tradebot.backtest.filters import research_gate_reason
    from tradebot.config import Config
    monkeypatch.setattr(Config, "PROB_THRESHOLD_BUY", 0.65)
    monkeypatch.setattr(Config, "PROB_THRESHOLD_SELL", 0.35)
    monkeypatch.setattr(Config, "MIN_ATR_TO_TRADE", {"EURUSD": 0.0005})
    assert research_gate_reason("EURUSD", "BUY", 0.70, 0.0006) == ""
    assert research_gate_reason("EURUSD", "SELL", 0.30, 0.0006) == ""
    assert "XGB" in research_gate_reason("EURUSD", "BUY", 0.60, 0.0006)
    assert "XGB" in research_gate_reason("EURUSD", "SELL", 0.40, 0.0006)
    assert "ATR" in research_gate_reason("EURUSD", "BUY", 0.70, 0.0004)
    assert "ATR" in research_gate_reason("EURUSD", "BUY", 0.70, float("nan"))
    assert research_gate_reason("XAUUSD", "BUY", 0.70, 0.1) == ""  # no ATR floor configured
