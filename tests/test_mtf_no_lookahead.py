"""An M5 row must only see M15/H1 candles that had closed by that M5 candle's close."""
import numpy as np
import pandas as pd

from antigravity.features.features import _align_closed


def test_htf_values_only_after_close():
    m5 = pd.date_range("2026-01-05 10:00", periods=12, freq="5min")
    m15 = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=pd.date_range("2026-01-05 10:00", periods=4, freq="15min"))
    out = _align_closed(m15, m5)["v"]
    # M15 candle opened 10:00 closes 10:15: first visible on the M5 candle opened 10:10 (closes 10:15).
    assert np.isnan(out[pd.Timestamp("2026-01-05 10:05")])
    assert out[pd.Timestamp("2026-01-05 10:10")] == 1.0
    assert out[pd.Timestamp("2026-01-05 10:20")] == 1.0
    assert out[pd.Timestamp("2026-01-05 10:25")] == 2.0
