# Strategy research: EURUSD M5 XGBoost signal (2025)

Reproduce: `python -m scripts.research probs --label barrier --train-bars 10000`, then `sweep --stage 1|2`, then `final`.
Data: Dukascopy EURUSD M1 → M5, 2025-01-01..2025-12-31 (310 days, built by the cache-only builder).
Costs: 1.2 pip spread on every trade, next-candle fills, stop assumed first when a candle hits both (scripts/backtest.py rules).

## Protocol

- Every probability is walk-forward out of sample (model retrained every 2000 candles on the candles before them).
- Exits, thresholds, filters and the model variant were chosen on the **tuning period** only (signals before 2025-09-01;
  with the training window, tested candles start 2025-03-07 for 10k-bar models, 2025-04-28 for 20k-bar models).
- **Holdout** 2025-09-01..2025-12-31 was evaluated once, after the choice was written into `scripts/research.py`.
  Tuning-period probabilities were checked to be identical before and after the full-year data was added.

## What was tried: 168 combinations, 4 model variants

| Stage | Model variants (walk-forward runs) | Grid | Combos | Positive |
|---|---|---|---|---|
| 1 | label {percentile (current), barrier}, 20k-bar training | thresholds {.56/.44, .60/.40, .65/.35} × exits {3/4.5, 2/2, 1.5/3 ATR, 48 bars} × session {all, 07–22 UTC} × H1-trend filter {off, on} | 72 | 1 (+0.016R) |
| 2 | same labels, 10k-bar training (more tuning months) | thresholds as above × exits + {4/4 ATR, 96 bars} × session × min ATR {0, 0.0005} (trend dropped: never helped) | 96 | 6 |

- *barrier* label (new, `Config.TARGET_MODE`): 1/0 = which of close ± 2 ATR is touched first within 48 candles, so the
  target is about what a stop/target trade actually lives on, instead of the old 6-candle percentile move.
- Raw skill, tuning period: AUC of the probabilities vs the barrier outcome is 0.51 (percentile label) and 0.53 (barrier label).
- Median ATR is ~4.3 pips, so a 2-ATR stop is ~8.5 pips and the 1.2-pip spread costs ~0.14R per trade. That is why
  most combinations lose and why the ATR floor and wider exits help.
- Session and H1-trend filters did not help in any variant. XGBoost hyper-parameters and feature pruning were not tried.

Full tables: `data/research/sweep_tuning_stage1.csv`, `sweep_tuning_stage2.csv`. Final numbers: `data/research/final.json`.

## Result

Chosen (best of stage 2): barrier label, 10k-bar training, BUY ≥ 0.65 / SELL ≤ 0.35, SL 4 ATR, TP 4 ATR, close after 96 candles,
trade only when M5 ATR ≥ 0.0005. Random baseline = same candles, coin-flip direction, same exits, 200 runs.

| | Trades | Win rate | Expectancy R | PF | Total R | Max DD R | Random mean / p95 R |
|---|---|---|---|---|---|---|---|
| Old setup, tuning (percentile, .56/.44, 3/4.5 ATR, 48 bars) | 545 | 40.4% | −0.059 | 0.89 | −32.2 | 40.2 | – |
| Chosen, tuning (Mar–Aug) | 79 | 60.8% | +0.200 | 1.63 | +15.8 | 5.0 | −0.052 / +0.099 |
| **Chosen, holdout (Sep–Dec)** | **15** | **46.7%** | **+0.018** | **1.06** | **+0.3** | **2.9** | −0.048 / +0.240 |

Tuning t-stat is ~2.0 on 79 trades, the best of 168 tries, and ~60% of its R came from April (tariff volatility).
The ATR floor leaves very few trades in the calmer autumn.

**Verdict: no proven edge. The chosen setup is flat on the holdout (+0.02R on 15 trades, inside the random-entry range); the tuning result is consistent with selection luck.**

Note: `scripts/backtest.py` on the full year now prints "EDGE" (94 trades, +0.17R), but 79 of those trades are in the
period the setup was picked on. Do not read that line as confirmation.

## Applied to the code (all behind config, nothing retrained)

- `Config.TARGET_MODE = "barrier"`, `TARGET_BARRIER_ATR = 2.0`, `TARGET_HORIZON = 48` (label; used at the next retrain).
- `Config.PROB_THRESHOLD_BUY/SELL = 0.65/0.35`, `MIN_ATR_TO_TRADE = {"EURUSD": 0.0005}`: checked live in
  `apply_hybrid_filters` (raw XGB prob + ATR, via `tradebot/backtest/filters.research_gate_reason`) and in `scripts/backtest.py`.
- `MICRO_SL_ATR_MULT = MICRO_TP1_ATR_MULT = 4.0`. The 96-candle time exit is **not** in the live trade manager (it has no time exit),
  and live also uses the RF vote, TP2/smart exit and other filters the backtest does not replay.
- `train_csv` / `backtest` default to a 10k-candle training window and, with the barrier label, a 48-candle embargo.
- The live EURUSD model was **not** retrained (holdout did not beat the baseline). The existing artifacts were trained on the
  percentile label; if the lead keeps these settings, retrain first or revert `TARGET_MODE`.

## What would be needed next

1. More out-of-sample data before any money: 2024 and 2026 EURUSD, and GBPUSD/XAUUSD, run through `final` unchanged.
2. Lower cost per R: a raw-spread account (~0.2 pip + commission) or H1 bars, where the spread is a far smaller share of the stop.
3. Better inputs than M5 indicator lags (AUC 0.53 is too little to pay 0.1–0.15R per trade): e.g. cross-asset/rates data, order flow.
4. "80% accuracy" is not a meaningful goal here: a win rate can be bought with a tiny target and wide stop while losing money.
   The measure is expectancy in R after spread, against random entries, on data the choice never saw.

## Lead's follow-up (2026-12-07, after this report)

- Kept the chosen settings over the old ones (the old setup lost −0.06R/trade over 545 tuning trades; the chosen one is
  flat on the holdout with far fewer trades) and **retrained the live EURUSD model** with them on the latest 10k candles
  of 2025 (`scripts.train_csv`), so the bot runs the label and gate that were tested.
- `Config.SYMBOLS` cut to EURUSD, the only symbol tested and retrained.
- The 96-candle time exit is now live: `TradeManager.check_time_exits`, `Config.MAX_HOLD_BARS`.
- Still not replayed by the backtest: the RF vote, TP2 / smart exit, news filter and Grok guard.

## Forward test on late-2026 data (`scripts/forward_test.py`)

The retrained live EURUSD model, unchanged, on Yahoo M5 candles 2026-09-25 → 2026-12-04 (after all its training data),
with the live gate and exits: **0 trades**. M5 ATR median was 2.7 pips (3% of candles reach the 0.0005 floor) and the
model's probability clears 0.65/0.35 on 1.1% of candles; the two rarely coincide. In calm markets this setup stands aside.
Not loosened to force trades: that would be tuning on the test period.
