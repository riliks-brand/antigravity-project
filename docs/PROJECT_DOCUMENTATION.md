# Elite MT5 Trading Bot — Complete Project Documentation & Handoff Guide

> **Status Snapshot (Last Updated: December 6, 2026 | Codebase HEAD as of May 19, 2026)**
> **GitHub Repository:** `https://github.com/riliks-brand/antigravity-project` (branch: `main`)
> **Primary Purpose:** This document is the single source of truth for onboarding a collaborator (human developer or AI assistant such as Claude / Claude Code). It records what has been implemented, where work stopped, all known runtime/environment issues, and the exact root causes of trade accuracy & directional bias problems found in the code and live logs.
>
> **Note on Legacy Docs:** `HANDOVER.md` (last updated May 6–7, 2026) is **outdated** (it still references LSTM in several sections and predates v6.1 fixes). Treat this document + `.kiro/specs/` + `XGBOOST_FIX_v6.1_SUMMARY.md` as authoritative.

---

## 1. Project Identity & Current State

| Item | Value |
|---|---|
| **Project Name** | Elite MT5 Trading Bot (v6.1 — XGBoost + Random Forest Ensemble) |
| **Language / OS** | Python 3.8+ on Windows (uses native `MetaTrader5` Python API) |
| **Broker / Account** | `MetaQuotes-Demo` (Login `5049001425`, Magic Number `121052`) |
| **Account Mode** | `MICRO_ACCOUNT_MODE = True` (simulates `$10`, forces `0.01` min lot, max `2` concurrent trades) |
| **Primary Timeframes** | `M5` (execution), `M15` (confirmation), `H1` (macro trend) |
| **Configured Symbols** | `EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `US30`, `BTCUSD` *(BTCUSD is unavailable on demo broker and skipped)* |
| **Entry Point** | `main.py` (orchestrator), `train_offline.py` (training), `monitor_xgb_fix.py` (diagnostics) |
| **Telegram Alerts** | `TELEGRAM_ENABLED = False` (credentials belong in `.env`, git-ignored) |

### High-Level Architecture
```
MT5 Terminal (OHLC + Ticks)
  └─> data_loader.py (M5/M15/H1)
        └─> features.py (Technicals + SMC + candles.py + pattern_detector.py + divergence.py + MTF)
              ├─> model_registry.py -> XGBoost (calibrated, 40 SHAP+RFE features, lag/rolling/delta)
              └─> model_registry.py -> Random Forest (500 trees, de-correlated interaction features)
                    └─> ensemble_engine.py (Dynamic weighting, RF noise gate, conflict check, H1 soft-block, thresholds)
                          └─> main.py (Rank score, memory similarity, hybrid filters, portfolio ranker)
                                └─> trade_manager.py + mt5_engine.py (Guards, correlation, sizing, MT5 execution, Smart Exit)
```

---

## 2. What Has Been Implemented (Chronological Summary)

### v1.0 – v3.3 (Apr – May 4, 2026)
- Migrated from legacy OTC binary scraper (archived in `archive/`) to native MT5 multi-symbol forex/index/gold trading.
- Built Phase 1 pattern detectors (`candles.py`, `pattern_detector.py`, `divergence.py`), Phase 2 dynamic exits (`smart_exit.py`), Phase 3 macro/news/alerts (`macro_context.py`, `news_filter.py`, `notifier.py`).
- Fixed train/test scaler data leakage and fixed stale `tick.time` session checks to use `datetime.utcnow()`.

### v4.0 – v5.3 (May 5 – May 7, 2026)
- **Replaced LSTM with XGBoost (`xgb_model.py`, `model_registry.py`, `ensemble_engine.py`, `main.py`)**: LSTM achieved 45–54% test accuracy (random coin flip); TensorFlow removed from active pipeline.
- **Scaled training data**: 17,280 → 99,000 M5 candles (~14 months) per symbol (`train_offline.py`).
- **Added 5-Fold Walk-Forward Validation (`walk_forward_validate`)** + weekly auto-retraining hook (`main.py` Sunday `02:00 UTC`) + model hot-reload.
- **Balanced Target Labeling (`features.py:generate_target_column`)**: Replaced fixed ATR move threshold (which generated almost all-BUY labels in uptrends) with a rolling 2000-candle 33%/67% percentile target (`BUY=1` top 33%, `SELL=0` bottom 33%, middle `NaN` filtered).
- **SHAP + RFE Feature Selection (`xgb_model.py:smart_feature_selection`)**: Reduces `80` `SelectKBest` features → `60` SHAP (balanced 1000 BUY / 1000 SELL sample) → `40` RFE features per symbol.
- **Other fixes**: Added rotating log setup (`logging_setup.py`), per-symbol `ATR_LOOKAHEAD_MULT_PER_SYMBOL`, preserved OB/FVG columns for `main.py`, tuned `SMART_EXIT_DANGER_THRESHOLD` (`3.0 → 4.0`) and `SMART_EXIT_MIN_CANDLES_OPEN` (`3 → 5`), switched hybrid ADX filter to `H1_ADX` with `ADX_RANGING_THRESHOLD = 15`.

### v6.0 – v6.1: XGBoost BUY Bias Fix (May 17 – May 18, 2026)
- Spec: `.kiro/specs/xgboost-buy-bias-fix/` (all 16 tasks marked `[x]` complete) + `XGBOOST_FIX_v6.1_SUMMARY.md`.
- **Fixed calibration leakage (`xgb_model.py`)**: Switched from 80/20 split (where calibration ran on data already seen during training) to chronological **60% train / 20% unseen calibration / 20% test** split with `CalibratedClassifierCV(method='isotonic', cv='prefit')`.
- **Aligned hyperparameters**: `n_estimators=300`, `max_depth=4`, `learning_rate=0.02`, `min_child_weight=30`, `reg_alpha=0.2`, `reg_lambda=1.5`, `max_delta_step=1`, `scale_pos_weight` capped at `1.2`.
- **Fixed 80-vs-40 feature mismatch**: Updated `model_registry.py:predict_xgb()`, `xgb_model.py:XGBModel.predict_proba()`, and `train_offline.py:visualize_predictions` to index `xgb_features` (40 features) directly instead of stale `selected_indices_`.
- **Retrained all 5 active symbols on May 18, 2026 (`00:28–00:41` in `bot.log`)**:
  - `EURUSD`: XGB WFV `59.43%` (`std=1.04%`, stability `98.3%`), Static `60.64%`, Test dist `BUY=18.6% SELL=11.3% NOISE=70.1%`
  - `GBPUSD`: XGB WFV `60.61%`, Static `60.76%`, Test dist `BUY=21.3% SELL=17.3% NOISE=61.4%`
  - `USDJPY`: XGB WFV `57.69%`, Static `58.74%`, Test dist `BUY=17.3% SELL=9.0% NOISE=73.7%`
  - `XAUUSD`: XGB WFV `59.03%` (`std=0.92%`, stability `98.4%`), Static `56.38%`, Test dist `BUY=12.7% SELL=18.7% NOISE=68.6%`
  - `US30`: XGB WFV `56.79%` (`std=1.50%`, stability `97.4%`), Static `58.53%`, Test dist `BUY=16.8% SELL=22.3% NOISE=60.9%`

### v6.1: Bot Performance & Trading Unblock Fixes (May 18 – May 19, 2026 — commit `dfe8e8c`)
- Spec 1: `.kiro/specs/bot-performance-trading-fix/` (all tasks `[x]` complete):
  1. **PatternDetector caching (`pattern_detector.py`, `features.py`)**: Per-symbol `_pattern_cache` supports full computation, incremental lookback (`CACHE_LOOKBACK = 1000`), and 0-row cache hits.
  2. **Softened `COUNTER_TREND_H1` (`ensemble_engine.py`, `config.py`)**: Replaced hard HOLD block with pass-through when `xgb_prob >= 0.75` (`COUNTER_TREND_XGB_OVERRIDE_THRESHOLD`) and `-0.04` penalty (`COUNTER_TREND_PENALTY`) otherwise.
  3. **Pacific session (`trade_manager.py`, `ensemble_engine.py`, `mt5_engine.py`, `config.py`)**: Added `"Pacific"` for UTC `22:00–23:59` (`TRADE_SESSION_PACIFIC = True`, `PACIFIC_POSITION_SIZE_MODIFIER = 0.5`, neutral bonus `0.0`), eliminating `"UNKNOWN"` gap.
  4. **Threshold recalibration (`ensemble_engine.py`, `config.py`)**: Lowered live thresholds to `BUY` `0.58/0.57/0.56` and `SELL` `0.42/0.43/0.44` (ranging/transitioning/trending); kept diagnostic mode at `0.62/0.38`.
- Spec 2: `.kiro/specs/data-loader-candle-limit-fix/` (code & tests implemented in `dfe8e8c`, though `tasks.md` checkboxes remain `[ ]`):
  - Removed hardcoded `max(count, 99000)` override in `data_loader.py:fetch_mt5_ohlc()`, restoring `count = count or Config.DATA_POINTS` (`2000`), and documented `Config.DATA_POINTS` in `config.py`.
- **Automated Test Verification (Verified Dec 6, 2026 under Python 3.8)**:
  - `C:\Users\Ahmed-Mohamed\AppData\Local\Programs\Python\Python38\python.exe -m pytest tests/ -q` → **89 passed in 84.58s** (all 5 test suites in `tests/`).

---

## 3. Where We Stopped & What Is Pending

1. **Last Live Bot Session Ended Before `dfe8e8c` (`2026-05-19 18:15` local / `15:15 UTC`)**:
   - The final live log entries in `bot.log` still show `[Data] Requesting 99000 candles` and `[Patterns][GBPUSD] Full computation — 99000 rows`, because `data-loader-candle-limit-fix` was committed at `18:17` (`dfe8e8c`) *after* that bot run stopped.
   - **Pending verification**: Run `main.py` live with MT5 open and verify:
     - `DataLoader` requests `2000` candles (not `99000`).
     - `bot.log` prints `[Patterns][SYMBOL] Cache hit` on cycle 2+.
     - Full 6-symbol evaluation completes in seconds rather than minutes.
   - Check off `.kiro/specs/data-loader-candle-limit-fix/tasks.md` once live-verified.

2. **Two Open Trades Left in `active_trades.json` (`2026-05-19T15:16:40Z`)**:
   - Ticket `#56721503837`: `BUY GBPUSD` @ `1.33944` (`SL=1.33751`, `TP1=1.34236`, `TP2=1.34333`, `entry_h1_trend=-1` counter-trend).
   - Ticket `#56721614112`: `BUY USDJPY` @ `159.095` (`SL=158.892`, `TP1=159.400`, `TP2=159.502`, `entry_h1_trend=1`).
   - On a fresh demo session, reconcile/clean `active_trades.json` if these demo tickets have already closed on MT5.

3. **Unfinished Roadmap & Production Readiness Items**:
   - Fix the **trade accuracy, directional bias, and trade-tracking bugs** in Section 4 before running unsupervised or increasing lot sizes.
   - Add LightGBM (`XGB + RF + LGBM`) or rebuild RF so the second ensemble model contributes genuine signal diversity.
   - Move MT5 credentials out of `config.py` into `.env`.
   - Disable `MICRO_ACCOUNT_MODE` once real/demo equity > `$100` and strategy expectancy is positive.
   - Fix ForexFactory news filter (`HTTP 403`) and optionally enable Telegram (`setup_telegram.py`).

---

## 4. CRITICAL: Trade Accuracy, Directional Bias & Execution Bugs

Live data analysis (`ensemble_decisions.csv`, `bot.log`, `trading_history.csv`, and `xgb_features_*.joblib`) uncovered **multiple active root causes** explaining why live trade accuracy and directional balance remain broken even after v6.1 calibration. **Read these carefully before tuning thresholds or retraining.**

### [CRITICAL #1] Multi-Timeframe Lookahead Leakage in `features.py:inject_mtf_features()`
- **Location**: `features.py` lines `229–258` (`inject_mtf_features`).
- **Root Cause**: MT5 stamps every bar with its **bar open time** (e.g., an `M15` bar stamped `12:00` closes at `12:14:59`; an `H1` bar stamped `12:00` closes at `12:59:59`). During training, `df_confirm[mtf_cols].reindex(df.index, method='ffill')` and `df_trend[mtf_cols].reindex(df.index, method='ffill')` align `M5` candles at `12:00`, `12:05`, and `12:10` with the `12:00` M15/H1 bars whose `close`, `M15_RSI`, `H1_EMA_50`, and `H1_ADX` **already contain future price movements up to 10–55 minutes ahead** — directly overlapping the `lookahead=6` (`30 min`) M5 target!
- **Observed Impact**: `M15_RSI` became the **#1 SHAP feature for all 5 symbols**, inflating offline WFV accuracy to `57–61%`. In live trading, the active M15/H1 bar has not closed yet, so that future information does not exist and live accuracy drops sharply.
- **How to Fix**: Shift `df_confirm` and `df_trend` by 1 bar (`shift(1)`) or align strictly on higher-timeframe **close time** (`bar_open + timeframe_duration`) before `reindex(..., method='ffill')`, so an M5 bar only ever reads **already-completed** M15 and H1 bars (both in training and inference, or handle the live forming bar consistently).

### [CRITICAL #2] Non-Stationary Raw Price Levels Selected by XGBoost → Persistent Live BUY Bias
- **Location**: `features.py`, `xgb_model.py` (`prepare_tabular_data`, `smart_feature_selection`), `xgb_features_*.joblib`.
- **Root Cause**: Feature engineering retains absolute price-level columns (`open`, `high`, `low`, `close`, `EMA_50`, `EMA_200`, `BB_high`, `BB_low`, `BB_mid`, `Pivot`, `R1`, `R2`, `S1`, `S2`, `M15_EMA_50`, `H1_EMA_50`, `H1_EMA_200`, `active_bullish_ob`, `active_bearish_ob`, `last_fvg_price` + their lags/rolling means). Inspecting the saved 40-feature lists in `xgb_features_*.joblib` confirms **10–15 of 40 features** for `EURUSD`, `GBPUSD`, and `USDJPY` are raw price levels (e.g., `GBPUSD` includes `close`, `high`, `low`, `EMA_50`, `EMA_50_lag1`, `EMA_50_lag5`, `EMA_50_roll5_mean`, `M15_EMA_50`, `BB_high`, `BB_low`, `active_bullish_ob`, `active_bearish_ob`, `last_fvg_price`, `S2`).
- **Observed Impact**: When currency pairs trade at higher absolute price levels than the 14-month training median (e.g., `USDJPY ≈ 159.09` on May 19), trees split on raw price levels associated with historical uptrends and output extreme BUY probabilities (`0.85–0.93`). By contrast, `XAUUSD` (whose 40 selected features happened to exclude raw `close`/`EMA` levels) did emit SELL (`0.2802` on May 19). Additionally, `IsotonicRegression` calibration creates discrete step plateaus — on May 19 live rows, `EURUSD` repeatedly output exact `0.852713` and `GBPUSD` exact `0.850746`.
- **How to Fix**: Drop all absolute price-level columns (and their raw lags/rolling means) before XGBoost feature selection, keeping only stationary relative features (`ema_spread`, `dist_to_R1/S1/Pivot`, `BB_position`, `BB_width`, `RSI`, `ADX`, `ROC_*`, `ATR`-normalized distances, returns `%`, deltas). Re-evaluate calibration (Platt/sigmoid or purged K-fold calibration) after removing non-stationary columns.

### [CRITICAL #3] `main.py` Line 547 (`MIN_GLOBAL_SCORE = 0.55`) Blocks Almost All Valid SELL Signals
- **Location**: `main.py` lines `500–549` and `config.py` line `95` (`MIN_GLOBAL_SCORE = 0.55`).
- **Root Cause**: `ensemble_engine.py` Step 13 emits `SELL` only when `final_prob < 0.44` (trending) or `< 0.42` (ranging). However, `main.py` sets `base_prob = decision.final_prob` (`< 0.44`), adds `context_boost` (max `+0.03`), and then checks `if final_rank_score < Config.MIN_GLOBAL_SCORE:` (`0.55`).
- **Observed Impact**: Without an SMC event multiplier (`event_strength > 1.25`), **every valid SELL signal (`final_prob <= 0.44`) is mathematically dropped at line 547**! Furthermore, `opportunities.sort(key=lambda x: x['rank_score'], reverse=True)` ranks weak BUY signals (`0.56`) above the strongest SELL signals (`0.10–0.35`), and `compute_memory_similarity` / `sym_perf_mod` push `final_rank_score` downward in the wrong semantic direction for SELL trades.
- **How to Fix**: Convert `base_prob` into directional confidence before ranking/gating:
  ```python
  dir_confidence = base_prob if direction == "BUY" else (1.0 - base_prob)
  ```
  Apply `context_boost`, `memory_bias_local`, `sym_perf_mod`, and `MIN_GLOBAL_SCORE` against `dir_confidence`.

### [CRITICAL #4] Random Forest Is Dead Weight (`98–100%` Stuck in Noise Zone `[0.40, 0.60]`)
- **Location**: `train_offline.py` lines `412–421` (`RFModelSymbol`), `rf_model.py` lines `353–366`, `model_registry.py` lines `120–150`.
- **Observed Evidence**: Across **all live decision rows** in `ensemble_decisions.csv` (May 5–19, 2026), `rf_prob` fell inside `[0.40, 0.60]` **97.8%–100% of the time** (`~0.49–0.55`).
- **Root Cause**:
  1. `RFModelSymbol` in `train_offline.py` uses overly constrained trees (`max_depth=6`, `min_samples_split=50`, `min_samples_leaf=25`, `max_features='log2'`) that average out near `0.50` on noisy M5 forex data.
  2. `rf_model.py:RFModel.predict_proba()` applies power-law probability sharpening (`0.5 + sign * |p-0.5|^0.8`), **but `model_registry.py:predict_rf()` (used in live trading) never applies it**.
- **Impact**: RF never triggers `XGB_RF_CONFLICT` to veto bad XGB signals, yet pulls `weighted_avg` 35–45% toward `0.50` and applies a `|xgb - rf| * 0.30` disagreement penalty to every XGB signal.
- **How to Fix**: Tune/calibrate RF (or replace with LightGBM) so its probabilities cover `[0.25, 0.75]` meaningfully, and ensure `model_registry.py` matches training/inference transformations consistently.

### [CRITICAL #5] Trade Lifecycle & `trading_history.csv` Blindness (`trade_manager.py` + `main.py`)
- **Location**: `main.py` line `701`, `trade_manager.py` lines `573–654` & `716–814`.
- **Root Cause**:
  1. `main.py` sets MT5's native Take Profit to **`tp1_points`** (`TP1`), while `MICRO_FORCE_MIN_LOT = True` forces `0.01` lot (broker minimum — cannot be partially closed by 50%).
  2. Whenever a trade hits SL or TP1 on MT5 between 10s polls, MT5 closes 100% of the position natively. On the next poll, `trade_manager.on_tick()` tries `_execute_partial_close()` or `_close_trade()`, fails with `Code: 10013 | Invalid request`, hits `[SAFETY] Position #... no longer exists! Natively closed by MT5`, and deletes the trade **without** querying `mt5.history_deals_get()`, updating `daily_pnl` / `consecutive_losses`, or calling `_log_trade_history(trade)`.
- **Observed Impact**: In `bot.log`, **29+ trades** were removed via `[SAFETY] ... Natively closed by MT5`, with **0** `[TP1 HIT]`, **0** `[TP2 HIT]`, and **0** `[SL HIT]` records; `trading_history.csv` contains only **1 single row** (`2026-05-05` `SMART_EXIT`). Consequently, `compute_memory_similarity()`, `get_symbol_performance_modifier()`, `COOLDOWN_AFTER_LOSSES`, and `monitor_xgb_fix.py` trade metrics are completely blind.
- **How to Fix**:
  - Set MT5 native TP to `TP2` (if partial close at `TP1` is desired and `volume >= 2 * info.volume_min`) or skip partial-close/trailing when `volume <= info.volume_min`.
  - In `[SAFETY]` native-close recovery (and `_rebuild_from_mt5`), query `mt5.history_deals_get(position=trade.ticket)` to retrieve actual `close_price`, realized `profit`, update `daily_pnl` / `consecutive_losses`, trigger `notifier`, and call `self._log_trade_history(trade)`.

### [CRITICAL #6] `train_offline.py` Overwrites `model_registry.py` on Every Run
- **Location**: `train_offline.py` lines `577–734` (`REGISTRY_CODE`) and `803–807`.
- **Root Cause**: Every run of `train_offline.py` (including weekly Sunday `02:00 UTC` auto-retrain launched by `main.py`) overwrites `model_registry.py` with the hardcoded `REGISTRY_CODE` string inside `train_offline.py`, which still contains older `selected_indices_` logic and lacks the v6.1 fix applied to `model_registry.py` in commit `0b4829c`.
- **How to Fix**: Remove `REGISTRY_CODE` and lines `803–807` from `train_offline.py` so `model_registry.py` is version-controlled as a normal module.

### [HIGH #7] `features.py` ATR Row-Dropping & Unit Mismatch (`0.0002`)
- **Location**: `features.py` line `554`, `main.py` line `139`, `config.py` line `220`.
- **Root Cause**:
  1. `features.py:feature_engineering_pipeline()` executes `df = df[df['ATR'] >= Config.ATR_THRESHOLD]` (`0.0002`). Dropping rows inside the DataFrame creates timestamp gaps before `xgb_model.engineer_lagged_features()` (`shift(1/3/5)`) and `rf_model.engineer_rf_features()` (`rolling(10/20/50)`). Worse, during live inference, if the **latest** candle has `ATR < 0.0002`, it gets dropped so the model predicts on an **older candle**.
  2. `main.py` line `139` compares `Volatility` (`ATR / close`, unitless) against `Config.ATR_THRESHOLD` (`0.0002`), while `features.py` compares raw `ATR` (price units: `0.0002` is tiny for `USDJPY ~ 159` or `XAUUSD ~ 4700`, normal for `EURUSD ~ 1.17`) against the exact same constant.
- **How to Fix**: Do not drop rows inside `feature_engineering_pipeline()` during live inference (apply liquidity filtering as a trade filter on the latest bar only, and in training drop *after* lag/rolling feature computation or mask only targets). Separate `MIN_VOLATILITY_RATIO` from per-symbol `MIN_ATR`.

### [HIGH #8] `COUNTER_TREND_H1` Override (`0.75`) Amplifies Biased Signals
- **Location**: `ensemble_engine.py` lines `439–458`, `config.py` line `292`.
- **Observed Evidence**: On May 19 (`18:03–18:15`), `EURUSD`, `GBPUSD`, and `US30` all had `H1_trend = -1`, yet biased XGBoost outputs (`0.85–0.90`) triggered `COUNTER_TREND OVERRIDE >= 0.75 -> PASS`, opening `#56721503837 BUY GBPUSD` directly against the H1 downtrend.
- **Recommendation**: Until Critical #1 and #2 are fixed and retrained, tighten `COUNTER_TREND_XGB_OVERRIDE_THRESHOLD` (or re-enable H1 counter-trend restriction).

### [MEDIUM #9–#12] Operational, Tooling & Monitoring Bugs
- **#9 — News Filter Failing Open (`HTTP 403`)**: `bot.log` shows `[News] ForexFactory returned status 403`. `news_filter.py` returns `[]` on 403, so high-impact news releases are **not** blocked. Switch to ForexFactory's JSON calendar endpoint (`nfs.faireconomy.media`) or another economic calendar feed.
- **#10 — `monitor_xgb_fix.py` & `ensemble_decisions.csv` Schema Mismatches**:
  - `monitor_xgb_fix.py:load_trading_history()` fails with `Error loading trading_history.csv: 'timestamp'` because `trade_manager.py` writes `close_time` and `pnl` (not `timestamp` and `profit`).
  - `ensemble_engine.py:_log_decision()` does not save `symbol` in `ensemble_decisions.csv`, so `monitor_xgb_fix.py --symbol <SYM>` cannot filter by symbol.
- **#11 — Tests Pollute Live Logs & CSV**: `tests/test_bot_perf_fix.py` calls `ensemble_predict()` without mocking `_log_decision()`, appending thousands of synthetic rows (`0.65`, `0.35`, `0.50`) into `ensemble_decisions.csv` and `bot.log` (visible on May 17, 18, and 19 — distorting `monitor_xgb_fix.py` output!). Mock `_log_decision` and file logging in tests.
- **#12 — Minor `mt5_engine.py` Bugs**:
  - Line `133`: `sym = symbol or Config.FOREX_SYMBOL` (`Config.FOREX_SYMBOL` does not exist; use `getattr(Config, ...)` like `data_loader.py`).
  - Lines `247–252`: Pacific `0.5x` lot multiplier in non-micro mode does not re-clamp `lot_size` to `info.volume_min` / `info.volume_step`, risking `0.00` lot rejections.

---

## 5. Environment, Setup & Running Instructions

### ⚠️ Critical Python Environment Trap (`venv` vs Python 3.8)
On the current development machine (`D:\Candlestick_Detection`):
- **`.\venv\Scripts\python.exe`** is an older **Python 3.13.3** environment (with `tensorflow 2.21.0`) and is **MISSING** `xgboost`, `shap`, `python-dotenv`, and `hypothesis`!
- **`run_bot.ps1` line 14 defaults to `venv\Scripts\python.exe`**, so running `.\run_bot.ps1` directly will fail unless `venv` is recreated!
- The working environment that passes all 89 tests is **Python 3.8**:
  `C:\Users\Ahmed-Mohamed\AppData\Local\Programs\Python\Python38\python.exe`

### Recommended Clean Setup (For Collaborator / New Machine)
```powershell
git clone https://github.com/riliks-brand/antigravity-project.git
cd antigravity-project

# Create a fresh Python 3.10/3.11 (or 3.8) venv — note MetaTrader5 requires Windows + MT5 terminal
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
pip install pytest hypothesis   # for running the test suite
```

### Key Commands
```powershell
# Run full test suite (89 tests — note: temporarily writes to bot.log & ensemble_decisions.csv)
pytest tests/ -q

# Monitor XGBoost & ensemble decision distribution
python monitor_xgb_fix.py

# Retrain all per-symbol XGB + RF models (requires MT5 Terminal open & logged in)
python train_offline.py

# Run live bot (Windows + MT5 Terminal open with "Allow Algorithmic Trading")
python main.py
```

---

## 6. File Map & Cleanup Notes

### Active Core Files
- `main.py` — Master 10s loop, portfolio evaluation, ranking, hybrid filters, execution dispatch, weekly retrain trigger.
- `config.py` — All parameters, thresholds, risk tiers, session windows, correlation rules, demo MT5 credentials.
- `data_loader.py` — MT5 OHLC/tick fetcher (`DATA_POINTS = 2000` fixed in `dfe8e8c`).
- `features.py` — Core indicators, SMC (BOS/OB/FVG/Liquidity), Pattern/Divergence calls, MTF injection, target generation.
- `candles.py`, `pattern_detector.py`, `divergence.py` — Phase 1 pattern detectors (`pattern_detector.py` includes symbol cache).
- `xgb_model.py`, `rf_model.py`, `model_registry.py`, `train_offline.py` — ML training, calibration, SHAP+RFE, inference routing.
- `ensemble_engine.py` — Dynamic weighted voting, RF gate, conflict check, H1 soft-block, tiered thresholds.
- `trade_manager.py`, `mt5_engine.py`, `smart_exit.py` — MT5 execution, risk/lot sizing, guards, trailing/partial/smart exits.
- `news_filter.py`, `macro_context.py`, `notifier.py`, `logging_setup.py` — Economic calendar, DXY strength, Telegram, rotating logs.
- `monitor_xgb_fix.py`, `setup_telegram.py`, `run_bot.ps1` — Diagnostics & operational helpers.

### Specs, Docs & Tests
- `.kiro/specs/xgboost-buy-bias-fix/` — Calibration & BUY bias spec (complete).
- `.kiro/specs/bot-performance-trading-fix/` — Caching, H1 soft-block, Pacific session, threshold spec (complete).
- `.kiro/specs/data-loader-candle-limit-fix/` — Candle count override fix spec (code/tests done; live check & `tasks.md` checkboxes pending).
- `tests/` — Authoritative test suite (`89 passed`: `test_bot_perf_fix.py`, `test_data_loader_candle_fix.py`, `test_xgb_bug_condition.py`, `test_xgb_preservation.py`, `test_xgb_additional_validation.py`).
- **Clutter / Legacy Files Safe to Clean Up**:
  - Root-level duplicate test scripts (`test_bug_exploration.py`, `test_calibration_improvement.py`, `test_preservation.py`, `test_xgb_bug_condition.py`, `test_xgb_fix.py`), `main_backup.py`, `fix_xgb_bias.py` (obfuscated patch script), `archive/` (old LSTM/OTC scripts & PDFs).
  - Tracked runtime artifacts in git (`bot.log`, `ensemble_decisions*.csv`, `__pycache__/*.pyc`, `.hypothesis/`) should eventually be untracked (`git rm --cached`) and ignored cleanly.
- **Security**: `.env` is git-ignored. Move `LOGIN` / `PASSWORD` / `SERVER` out of `config.py` into `.env` before deploying any real account.

---

## 7. Recommended Next Action Plan for Collaborator

1. **Fix Data/Feature Integrity First (Accuracy Root Causes)**:
   - Eliminate MTF lookahead in `features.py:inject_mtf_features()` (align only to **closed** M15/H1 bars).
   - Remove all raw price-level features (`close`, `high`, `low`, `EMA_*`, `BB_high/low/mid`, `Pivot/R*/S*`, `active_*_ob`, `last_fvg_price`) from XGBoost inputs in `xgb_model.py`.
   - Stop dropping rows inside `features.py` during live inference (`ATR < 0.0002`); fix `ATR` vs `Volatility` units.
2. **Fix Execution & Decision Logic**:
   - Fix `main.py` line `547` (`MIN_GLOBAL_SCORE`) to evaluate directional confidence for `SELL` signals.
   - Fix `trade_manager.py` native close handling (`mt5.history_deals_get`) + `TP2` native TP / micro-lot partial-close guard so every closed trade logs to `trading_history.csv`.
   - Remove `REGISTRY_CODE` overwrite from `train_offline.py`.
   - Fix RF dead-weight problem (apply sharpening in `model_registry.py` or upgrade RF / add LightGBM).
   - Add `symbol` column to `ensemble_decisions.csv` and fix `monitor_xgb_fix.py` column names (`close_time`, `pnl`), and mock `_log_decision` in `tests/`.
3. **Retrain & Validate**:
   - Run `python train_offline.py` to regenerate leak-free, stationary models for all 5 available symbols.
   - Run `pytest tests/ -q` and confirm all tests pass without modifying `bot.log` / `ensemble_decisions.csv`.
   - Run `python main.py` on Demo, verify `2000` candle fetches + `[Patterns] Cache hit` logs + balanced BUY/SELL signals + `trading_history.csv` population before ever going live.
