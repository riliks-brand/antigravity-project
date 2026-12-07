"""H1 rule signals in scripts/research2.py: right direction, and decided only from candles up to the signal candle."""
import numpy as np
import pandas as pd

from scripts.research2 import donchian_signal, ema_cross_signal, orb_signal, rsi_revert_signal


def _ohlc(close, start="2026-01-05 00:00"):
    close = pd.Series(close, dtype=float, index=pd.date_range(start, periods=len(close), freq="1h"))
    return pd.DataFrame({"open": close.shift().fillna(close.iloc[0]), "high": close + 0.0002, "low": close - 0.0002, "close": close})


def test_donchian_breaks_up_and_down():
    s = donchian_signal(_ohlc([1.0] * 10 + [1.01] + [1.0] * 10 + [0.99]), 5)
    assert s.iloc[10] == 1 and s.iloc[-1] == -1 and (s.iloc[:10] == 0).all()


def test_ema_cross_fires_once_on_the_cross():
    s = ema_cross_signal(_ohlc([1.0] * 30 + list(np.linspace(1.0, 1.05, 30))), 3, 10)
    assert (s == 1).sum() == 1 and (s == -1).sum() == 0


def test_orb_first_break_after_asian_range_only_once_a_day():
    close = [1.0] * 7 + [1.0, 1.01, 1.02] + [1.0] * 14       # 00-06 range, break at 08:00, again at 09:00
    s = orb_signal(_ohlc(close), end_hour=12)
    assert s.iloc[8] == 1 and s.sum() == 1


def test_rsi_revert_buys_a_selloff_in_a_range():
    close = [1.0 + 0.0001 * (-1) ** i for i in range(100)] + list(np.linspace(1.0, 0.996, 6))
    s = rsi_revert_signal(_ohlc(close), 30, 100)              # adx_max 100: range filter always on
    assert s.iloc[-1] == 1


def test_signals_do_not_look_ahead():
    rng = np.random.default_rng(1)
    df = _ohlc(1.0 + rng.normal(0, 0.001, 400).cumsum())
    cut = df.iloc[:300]
    for fn, kw in ((donchian_signal, {"n": 20}), (ema_cross_signal, {"fast": 10, "slow": 30}),
                   (orb_signal, {"end_hour": 12}), (rsi_revert_signal, {"lo": 30, "adx_max": 25})):
        pd.testing.assert_series_equal(fn(cut, **kw), fn(df, **kw).iloc[:300], check_dtype=False)
