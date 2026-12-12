"""
Free M5 history (bid prices) from Dukascopy's public datafeed, for backtesting without an MT5 terminal.

    python -m scripts.fetch_dukascopy --symbol EURUSD --start 2025-01-01 --end 2025-12-31

Writes data/<SYMBOL>_M5.csv (time = candle open, UTC). Each trading day is one small LZMA file of
one-minute candles; weekends and holidays come back empty and are skipped.
"""
import argparse
import lzma
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"
RECORD = struct.Struct(">5if")  # seconds from day start, open, close, low, high (in points), volume
POINT = {"USDJPY": 0.001, "XAUUSD": 0.001}  # everything else used here quotes in 1e-5


def _download(url: str, tries: int) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "backtest-fetch"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            if attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise
        time.sleep(min(60, 3 * 2 ** attempt))  # the feed answers 503 when hit too fast
    return b""


def fetch_day(symbol: str, day: pd.Timestamp, tries: int = 7, cache: Path = None) -> pd.DataFrame:
    """One day of one-minute candles. With `cache`, each raw day is kept so a rerun only fetches what is missing."""
    url = URL.format(sym=symbol, y=day.year, m=day.month - 1, d=day.day)  # Dukascopy months start at 0
    hit = cache / f"{symbol}_{day:%Y%m%d}.bi5" if cache else None
    if hit and hit.exists():
        raw = hit.read_bytes()
    else:
        try:
            raw = _download(url, tries)
        except OSError as e:  # skip, don't cache: a rerun picks the day up again
            print(f"skipped {day:%Y-%m-%d} ({e}); rerun to fill it in")
            return pd.DataFrame()
        time.sleep(1)  # the feed blocks bursts for a while; one request a second keeps it answering
        if hit:
            hit.write_bytes(raw)
    if not raw:
        return pd.DataFrame()
    data = lzma.decompress(raw)
    rows = [RECORD.unpack_from(data, i) for i in range(0, len(data), RECORD.size)]
    df = pd.DataFrame(rows, columns=["sec", "open", "close", "low", "high", "volume"])
    point = POINT.get(symbol, 0.00001)
    for c in ("open", "close", "low", "high"):
        df[c] = df[c] * point
    df["time"] = day + pd.to_timedelta(df["sec"], unit="s")
    return df.drop(columns="sec")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="EURUSD")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)

    cache = Path("data") / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    days = [d for d in pd.date_range(a.start, a.end, freq="D") if d.dayofweek != 5]  # Saturday never trades
    with ThreadPoolExecutor(a.workers) as pool:
        parts = list(pool.map(lambda d: fetch_day(a.symbol, d, cache=cache), days))
    m1 = pd.concat([x for x in parts if not x.empty]).set_index("time").sort_index()
    m1 = m1[m1["volume"] > 0]  # flat zero-volume minutes are the feed's filler, not trades
    m5 = m1.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["close"])
    m5 = m5.rename(columns={"volume": "tick_volume"})
    out = Path("data") / f"{a.symbol}_M5.csv"
    out.parent.mkdir(exist_ok=True)
    m5.to_csv(out, index_label="time")
    print(f"{out}: {len(m5)} M5 candles from {m5.index[0]} to {m5.index[-1]} ({len(days)} days requested)")


if __name__ == "__main__":
    main()
