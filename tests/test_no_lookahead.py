"""Model inputs for a candle may only use what was known when that candle closed."""
import numpy as np
import pandas as pd

from tradebot.features.features import _align_closed


def test_htf_values_only_after_close():
    m5 = pd.date_range("2026-01-05 10:00", periods=12, freq="5min")
    m15 = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=pd.date_range("2026-01-05 10:00", periods=4, freq="15min"))
    out = _align_closed(m15, m5)["v"]
    # M15 candle opened 10:00 closes 10:15: first visible on the M5 candle opened 10:10 (closes 10:15).
    assert np.isnan(out[pd.Timestamp("2026-01-05 10:05")])
    assert out[pd.Timestamp("2026-01-05 10:10")] == 1.0
    assert out[pd.Timestamp("2026-01-05 10:20")] == 1.0
    assert out[pd.Timestamp("2026-01-05 10:25")] == 2.0


def test_divergence_flags_do_not_change_when_future_bars_arrive():
    """A flag at bar t must be computable from bars <= t: adding later bars cannot change it."""
    from tradebot.features.divergence import add_divergence_features

    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 0.3, 600))
    df = pd.DataFrame({"high": close + 0.2, "low": close - 0.2, "close": close,
                       "RSI": 50 + 15 * np.sin(np.arange(600) / 7) + rng.normal(0, 3, 600)})
    cols = ["RSI_BullDiv", "RSI_BearDiv", "RSI_HiddenBullDiv", "RSI_HiddenBearDiv"]
    full = add_divergence_features(df.copy())[cols]
    for cut in range(100, 600):
        part = add_divergence_features(df.iloc[:cut].copy())[cols]
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


def _random_walk(n, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05", periods=n, freq="5min")
    c = 1.1 + np.cumsum(rng.normal(0, 0.0004, n))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + rng.uniform(0, 0.0003, n),
                         "low": np.minimum(o, c) - rng.uniform(0, 0.0003, n), "close": c,
                         "tick_volume": rng.integers(50, 500, n)}, index=idx)


def test_whole_feature_pipeline_ignores_future_candles():
    """Every model input for a candle must come out the same whether or not later candles exist."""
    import tradebot.features.pattern_detector as pdx
    from tradebot.backtest.walkforward import build_features
    from tradebot.models.xgb_model import engineer_lagged_features

    def build(d, sym):
        return engineer_lagged_features(build_features(d, sym))

    df = _random_walk(9000)
    full = build(df, "PREFIX_FULL")
    cols = [c for c in full.columns if c != "Target"]
    for cut in (4000, 5500, 7000, 8500):
        pdx._pattern_cache.clear()
        part = build(df.iloc[:cut], f"PREFIX_{cut}")
        common = part.index.intersection(full.index)
        assert len(common) > 500
        pd.testing.assert_frame_equal(part.loc[common, cols], full.loc[common, cols], check_exact=False, rtol=1e-7)


def test_xgb_inputs_carry_no_raw_prices():
    import numpy as np, pandas as pd
    from tradebot.models.xgb_model import engineer_lagged_features
    idx = pd.date_range("2025-01-01", periods=50, freq="5min")
    close = pd.Series(1.10 + np.arange(50) * 1e-4, index=idx)
    df = pd.DataFrame({"close": close, "open": close - 1e-4, "high": close + 2e-4, "low": close - 3e-4,
                       "EMA_50": close - 5e-4, "ATR": 1e-3, "RSI": 50.0}, index=idx)
    out = engineer_lagged_features(df)
    assert "close" not in out and "close_lag1" not in out
    assert np.allclose(out["EMA_50"], -0.5) and np.allclose(out["high"], 0.2)
    assert "close" in df  # the caller's frame (used for SL/TP and OB levels) is untouched
