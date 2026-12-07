# Research 2: does anything simple on H1 beat the M5 XGBoost signal? (EURUSD)

Reproduce: `python -m scripts.research2 fetch | xgb | tune | validate | forward` (outputs in `data/research2/`).

## Method

- **Why H1**: on M5 the 1.2-pip spread is ~0.14R per trade. On H1 (median ATR ~10 pips) a 3-ATR stop makes it ~0.04R.
- **Data**: Dukascopy EURUSD M5 (bid) → H1 (`resample_closed`) for 2025. Yahoo 1h (`EURUSD=X`, `GBPUSD=X`, `GC=F`) for 2026
  and the robustness symbols. Yahoo EURUSD sits ~3.5 pips above Dukascopy and its H1 ranges are ~10% wider; timestamps align (UTC).
- **Costs**: `tradebot/backtest/simulator.py` unchanged: next-open fills, spread on every trade (EURUSD 0.00012, GBPUSD 0.00015,
  gold 0.30, the last two assumed), stop first when a candle hits both, one position at a time, time exit.
  Random baseline: same entry candles, coin-flip side, same exits, 200 runs (`scripts/backtest.random_baseline`).
- **Protocol**: every combination run on 2025-01-01..2025-08-31 only → top 3 by expectancy (≥ 30 trades, one per family)
  written into the script → each looked at once on 2025-09-01..2025-12-31 → best of those written into the script → one
  run on 2026-01-01..2026-12-06 (Yahoo), then GBPUSD and gold with the same rules, no re-tuning.

## What was tried: 39 combinations (+ 3 validation looks, 1 forward run, 4 robustness runs)

Exits for every rule: SL/TP/time = 1.5/1.5 ATR/24 h, 2/4 ATR/48 h, 3/6 ATR/120 h (ATR 14, H1).

| Family | Rule | Params | Combos |
|---|---|---|---|
| Donchian breakout | close beyond previous n-candle high/low | n ∈ {20, 55} | 6 |
| Asian-range (London open) breakout | first close outside 00–07 UTC range, 07:00..end UTC, once a day | end ∈ {10, 13} | 6 |
| EMA cross | trade the cross of fast over slow EMA | (10,30), (20,50), (50,200) | 9 |
| RSI mean reversion | RSI(14) < lo buy / > 100−lo sell, only when ADX(14) < max | lo ∈ {30, 25} × max ∈ {20, 25} | 12 |
| XGBoost on H1 | live feature pipeline on H1 (+H4 confirm), barrier label, walk-forward 2000/250 candles, 48 embargo | thresholds .60/.40, .65/.35 | 6 |

XGBoost on H1 was the worst family (best −0.03R; tuning tests start 2025-05-13 because of the training window).
Full tuning table: `data/research2/tuning.csv`.

## Results

| Setup / period | Trades | Win rate | Exp. R | PF | Total R | Max DD R | Random mean / p95 R |
|---|---|---|---|---|---|---|---|
| EMA 20/50, 3/6 ATR, 120 h — tuning | 36 | 52.8% | +0.426 | 1.94 | +15.4 | 4.0 | +0.112 / +0.443 |
| EMA 20/50 — validation | 21 | 47.6% | +0.334 | 1.64 | +7.0 | 4.0 | +0.099 / +0.551 |
| Donchian 20, 3/6 ATR, 120 h — tuning | 76 | 38.2% | +0.087 | 1.15 | +6.6 | 7.3 | +0.075 / +0.334 |
| Donchian 20 — validation | 37 | 35.1% | −0.005 | 0.99 | −0.2 | 4.2 | +0.040 / +0.356 |
| RSI 30/70, ADX < 25, 1.5/1.5 ATR, 24 h — tuning | 50 | 54.0% | +0.080 | 1.17 | +4.0 | 4.0 | −0.043 / +0.184 |
| RSI 30/70 — validation | 21 | 47.6% | −0.048 | 0.91 | −1.0 | 4.0 | −0.088 / +0.238 |
| **Chosen: EMA 20/50 — 2026 forward (Yahoo)** | **58** | **36.2%** | **+0.034** | **1.05** | **+2.0** | **14.4** | **+0.012 / +0.290** |
| EMA 20/50 — GBPUSD 2025 / 2026 | 74 / 69 | 37.8% / 26.1% | +0.126 / −0.197 | 1.21 / 0.73 | +9.3 / −13.6 | 8.0 / 25.6 | +0.071 / +0.327 ; +0.012 / +0.264 |
| EMA 20/50 — gold 2025 / 2026 | 48 / 58 | 41.7% / 39.7% | +0.149 / +0.123 | 1.27 / 1.21 | +7.2 / +7.2 | 5.1 / 8.1 | +0.028 / +0.321 ; +0.161 / +0.445 |

Notes:
- The EMA cross was already inside the random range on validation (+0.33R vs p95 +0.55R); it went forward only because the
  protocol takes the best finalist. The random means are positive in 2025 because EUR trended hard (1.03 → 1.17): with a
  2:1 target and a drift, coin-flip entries win too. The trend, not the entry rule, made the tuning numbers.
- Small samples: 21–76 trades per cell; a ±0.3R spread between runs is noise at these counts.

**Verdict: no proven edge. The chosen H1 rule (EMA 20/50 cross) made +0.03R/trade on 2026 EURUSD, inside the random-entry
range, after not beating random on validation either. It loses on GBPUSD 2026 and is below random on gold 2026.
H1 cuts the spread drag (~0.04R vs ~0.14R), but nothing tested has skill. No live-bot change is proposed.**

What was not done: XGBoost hyper-parameters, the D1 trend frame for H1 XGBoost (needs ~8 months of warm-up), London-open
hour shifted for daylight saving, 2024 data, a raw-spread cost model.
