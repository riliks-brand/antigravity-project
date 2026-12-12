# config.py
# Professional MT5 Trading Bot â€” Elite Configuration v3.1
# Ensemble Edition (LSTM + Random Forest + Dynamic Voting)

try:
    import MetaTrader5 as mt5
    TF_M5, TF_M15, TF_H1 = mt5.TIMEFRAME_M5, mt5.TIMEFRAME_M15, mt5.TIMEFRAME_H1
except Exception:  # no MT5 and no bridge running: backtests from CSV run anyway. Values are MT5's own.
    TF_M5, TF_M15, TF_H1 = 5, 15, 16385
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # =========================================
    # MICRO ACCOUNT MODE ($10 Start)
    # Set to True for real small-capital accounts
    # This overrides risk tiers, lot sizing, and trade limits
    # =========================================
    MICRO_ACCOUNT_MODE = True    # <-- SET TO False WHEN ACCOUNT GROWS PAST $100
    MICRO_BALANCE_THRESHOLD = 100.0   # Auto-disable micro mode above this balance
    # =========================================
    # MetaTrader 5 Credentials & Connection
    # =========================================
    # Secrets live in .env (see .env.example), never in code.
    LOGIN = int(os.getenv("MT5_LOGIN", "0"))
    PASSWORD = os.getenv("MT5_PASSWORD", "")
    SERVER = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
    MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"

    # =========================================
    # Portfolio Symbols & Timeframes
    # =========================================
    # Only EURUSD has been backtested and retrained on the current features and label (docs/RESEARCH.md).
    # The others' models predate both; add a symbol back only after its own backtest and scripts.train_csv run.
    SYMBOLS = ["EURUSD"]   # was: EURUSD, GBPUSD, USDJPY, XAUUSD, US30, BTCUSD
    TRADE_CRYPTO_WEEKENDS = False          # Skip crypto analysis on weekends
    
    TIMEFRAME = TF_M5        # Primary execution timeframe
    TIMEFRAME_CONFIRM = TF_M15  # Confirmation timeframe
    TIMEFRAME_TREND = TF_H1     # Trend timeframe
    DATA_POINTS = 2000  # Live trading candle window (M5/M15/H1 signal generation).
                        # NOT a historical backfill size. Increase only if indicators
                        # require a longer lookback (e.g. 200-period MA on H1).

    # =========================================
    # LSTM Model Settings (Legacy â€” kept for backward compatibility only)
    # v5.0: XGBoost replaced LSTM as primary model
    # =========================================
    SEQUENCE_LENGTH = 60  # Legacy LSTM param â€” not used in v5.0
    PREDICT_LOOKAHEAD = 5
    
    # Phase 1 Diagnostic Mode
    DIAGNOSTIC_MODE = False

    # Decision Thresholds (v5.1 â€” calibrated from ensemble_decisions.csv analysis)
    # XGB typically outputs 0.55-0.62, after weighting final_score ~0.52-0.58
    # Thresholds adjusted down by 0.04 to capture real signals
    # Raw XGB gate, checked in the backtest and live (apply_hybrid_filters); chosen in docs/RESEARCH.md (was 0.56/0.44)
    PROB_THRESHOLD_BUY = 0.65
    PROB_THRESHOLD_SELL = 0.35
    MIN_ATR_TO_TRADE = {"EURUSD": 0.0005}   # M5 ATR floor in price units: spread is too large a share of R below it
    ADAPTIVE_THRESHOLD_ENABLED = True    # If True, thresholds shift with volatility

    # =========================================
    # Ensemble Engine (XGBoost + Random Forest) â€” v5.0
    # =========================================
    ENSEMBLE_ENABLED = True

    # Dynamic Weighting (shifts based on ADX / market state)
    # v5.0: XGB is primary, RF is complement
    ENSEMBLE_XGB_WEIGHT_TRENDING = 0.65    # XGB weight when ADX > threshold (trending)
    ENSEMBLE_RF_WEIGHT_TRENDING = 0.35     # RF weight when trending
    ENSEMBLE_XGB_WEIGHT_RANGING = 0.55     # XGB weight when ADX < threshold (ranging)
    ENSEMBLE_RF_WEIGHT_RANGING = 0.45      # RF weight when ranging

    # Legacy aliases (kept for backward compatibility)
    ENSEMBLE_LSTM_WEIGHT_TRENDING = 0.65
    ENSEMBLE_RF_WEIGHT_TRENDING_LEGACY = 0.35
    ENSEMBLE_LSTM_WEIGHT_RANGING = 0.55
    ENSEMBLE_RF_WEIGHT_RANGING_LEGACY = 0.45

    # Conflict Handling
    ENSEMBLE_CONFLICT_THRESHOLD = 0.50     # If |XGB - RF| > this â†’ SKIP trade
    ENSEMBLE_DISAGREEMENT_PENALTY = 0.30   # Penalty factor: final -= |XGB-RF| * penalty

    # RF Retraining Schedule
    RF_RETRAIN_EVERY_HOURS = 24            # Retrain RF every N hours
    RF_RETRAIN_EVERY_CANDLES = 288         # OR every N candles evaluated (288 = 24h of M5)
    RF_N_ESTIMATORS = 500                  # v5.1: 200 â†’ 500 (more trees for large dataset)
    RF_MAX_DEPTH = 10                      # Max tree depth (prevent overfitting)

    # Ensemble Logging
    ENSEMBLE_LOG_FILE = "ensemble_decisions.csv"

    # =========================================
    # Portfolio Smart Execution & Context Ranking
    # =========================================
    MIN_GLOBAL_SCORE = 0.55              # v6.0
    
    # Priority Context Boosts ( added to raw prediction )
    BOOST_STRONG_TREND = 0.02
    BOOST_HIGH_VOLATILITY = 0.01

    # Diversification limits
    MAX_USD_EXPOSURE = 2                 # Max concurrent open trades involving 'USD'
    
    # Anti-Spam / Correlation 
    CORRELATION_RULES = [
        {"pairs": ["EURUSD", "GBPUSD"], "type": "DIRECT"},  # Prevent same direction
        {"pairs": ["USDJPY", "US30"], "type": "DIRECT"},    # Prevent same direction
        {"pairs": ["XAUUSD", "USDJPY"], "type": "INVERSE"}  # Prevent buy XAU/buy USDJPY
    ]

    # =========================================
    # Risk Management
    # =========================================
    MAX_GLOBAL_RISK_PCT = 3.0            # Max active risk across entire portfolio
    DRAWDOWN_SURVIVAL_THRESHOLD = 2.0    # If overall Drawdown > this %, trigger survival mode
    SURVIVAL_RISK_MODIFIER = 0.5         # Reduce new trade risk by 50% in survival mode
    
    # Smart execution risk tiers
    # (Overridden by MICRO_ACCOUNT_MODE if active)
    RISK_TIER_STRONG = 1.0               # Final score >= 0.70
    RISK_TIER_WEAK = 0.5                 # Final score >= 0.60 and < 0.70
    
    # Micro Account Overrides (applied when MICRO_ACCOUNT_MODE = True)
    MICRO_RISK_TIER_STRONG = 2.0         # 2% of $10 = $0.20 risk per trade
    MICRO_RISK_TIER_WEAK = 1.0           # 1% of $10 = $0.10 risk per trade
    MICRO_MAX_CONCURRENT_TRADES = 2      # v6.0: max 2 concurrent micro trades
    MICRO_MAX_GLOBAL_RISK_PCT = 3.0      # Max 3% of balance at risk
    MICRO_SL_ATR_MULT = 4.0              # docs/RESEARCH.md (was 3.0)
    MICRO_TP1_ATR_MULT = 4.0             # docs/RESEARCH.md (was 4.5)
    MICRO_TP2_ATR_MULT = 6.0             # v6.0: wider TP2
    MAX_HOLD_BARS = 96                   # M5 candles (8h): time exit used by the backtest, docs/RESEARCH.md
    MICRO_FORCE_MIN_LOT = True           # Always use broker minimum lot (0.01)
    
    # Per-Symbol ATR Multiplier Overrides
    # Gold (XAUUSD) needs much wider SL/TP because it moves $5-15 per candle
    SYMBOL_ATR_OVERRIDES = {
        "XAUUSD": {"sl_mult": 4.0, "tp1_mult": 5.0, "tp2_mult": 7.0},
        "US30":   {"sl_mult": 3.5, "tp1_mult": 4.0, "tp2_mult": 5.5},
    }
    
    MAX_DAILY_LOSS_PCT = 5.0             # Kill switch: stop ALL trading if daily loss > X%
    MAX_CONCURRENT_TRADES = 2            # v6.0: reduced from 3
    
    # Session Limits
    SESSION_MAX_TRADES = 10              # Max number of successful executions per session
    SESSION_MAX_NEAR_MISS = 5            # Max number of near-miss activations per session
    NEAR_MISS_RISK_REDUCTION = 0.25      # ÙƒØ§Ù† 0.50 hardcoded â€” Near-miss Ø¨ÙŠØ§Ø®Ø¯ 25% Ù…Ù† Ø§Ù„Ù€ risk Ø¨Ø³

    # Cooldown: pause after N consecutive losses
    COOLDOWN_AFTER_LOSSES = 3
    COOLDOWN_DURATION_MINUTES = 30       # How long to pause
    
    # =========================================
    # Phase 2: Smart Exit Configuration
    # AI-Driven Dynamic Exits using reversal patterns
    # =========================================
    SMART_EXIT_ENABLED = True
    SMART_EXIT_DANGER_THRESHOLD = 4.0    # v5.1: Raised from 3.0 â€” was closing trades too early before TP
    SMART_EXIT_TIGHTEN_THRESHOLD = 2.5   # v5.1: Raised from 2.0 â€” tighten SL only on stronger signals
    SMART_EXIT_MIN_CANDLES_OPEN = 5      # v5.1: Raised from 3 â€” give trade more time to develop
    SMART_EXIT_ONLY_IN_PROFIT = True     # Only early-close if trade is in profit
    SMART_EXIT_TIGHTEN_ATR_MULT = 0.5    # Tighter trailing stop multiplier when danger detected

    # Equity Curve Protection
    EQUITY_MA_PERIOD = 20                # Moving average window for equity curve
    EQUITY_RISK_REDUCTION = 0.5          # Reduce risk to 50% if equity < MA

    # =========================================
    # Execution Safety
    # =========================================
    MAX_SPREAD_POINTS = 500              # Relaxed from 30 to allow Gold/Indices
    SLIPPAGE_TOLERANCE = 10              # MT5 deviation parameter (points)
    MAX_RETRIES = 2                      # Retry order_send on failure
    MAGIC_NUMBER = 121052                # Unique bot identifier

    # =========================================
    # Trade Management (Trailing / Partial)
    # =========================================
    # ATR Multipliers for SL/TP
    SL_ATR_MULT = 1.5                    # Stop Loss = ATR * 1.5
    TP1_ATR_MULT = 1.5                   # Take Profit 1 = ATR * 1.5 (Closer to avoid reversals)
    TP2_ATR_MULT = 2.0                   # Take Profit 2 (trailing target) = ATR * 2.0

    # Partial Close
    PARTIAL_CLOSE_PCT = 0.5              # Close 50% at TP1
    MOVE_SL_TO_BE_AFTER_TP1 = True       # Move SL to breakeven after TP1 hit

    # Trailing Stop
    TRAILING_STOP_ATR_MULT = 1.0         # Trail distance = ATR * 1.0
    TRAILING_ACTIVATE_ATR_MULT = 1.5     # Activate trailing after price moves 1.5 * ATR in profit

    # =========================================
    # Signal Deduplication
    # =========================================
    MIN_CANDLES_BETWEEN_TRADES = 3       # No same-direction trade within N candles

    # =========================================
    # Session Times (UTC hours)
    # =========================================
    # NOTE: We use mt5.symbol_info_tick().time for server time, not local clock
    SESSION_LONDON = (7, 16)
    SESSION_NY = (13, 22)
    SESSION_ASIA = (0, 9)
    
    # Session-Specific Trading Toggles
    TRADE_ONLY_IN_SESSIONS = True        # If True, enforces session filtering
    TRADE_SESSION_LONDON = True          # Enable trading during London session
    TRADE_SESSION_NY = True              # Enable trading during New York session
    TRADE_SESSION_ASIA = False           # Enable trading during Asia session (often lower liquidity)

    # =========================================
    # News Filter
    # =========================================
    NEWS_FILTER_ENABLED = True

    # Grok (xAI) risk desk: can only veto a new trade, never open one. Needs XAI_API_KEY in .env.
    AI_GUARD_ENABLED = True
    AI_GUARD_TTL_MIN = 30                # ask at most once per symbol per this many minutes
    NEWS_BLOCK_MINUTES_BEFORE = 15       # Block trading X min before high-impact news
    NEWS_BLOCK_MINUTES_AFTER = 15        # Block trading X min after high-impact news

    # =========================================
    # Feature Engineering
    # =========================================
    ATR_THRESHOLD = 0.0002               # Filter for low liquidity periods
    ATR_LOOKAHEAD_MULT = 1.2             # Default target threshold â€” overridden per-symbol below
    # v5.1: Per-symbol ATR lookahead multipliers â€” MUST match train_offline.py values exactly
    # These affect Target generation in generate_target_column() during live feature pipeline
    ATR_LOOKAHEAD_MULT_PER_SYMBOL = {
        "EURUSD": 1.2,
        "GBPUSD": 1.2,
        "USDJPY": 1.2,
        "XAUUSD": 1.5,   # Gold moves $5-15/candle â€” needs wider target threshold
        "US30":   1.5,   # Index moves 50-150pts/candle
        "BTCUSD": 1.8,   # Crypto high volatility
    }
    TARGET_MODE = "barrier"              # "percentile" (6-candle move ranks) or "barrier" (which ATR barrier is hit first)
    TARGET_BARRIER_ATR = 2.0             # barrier distance in ATRs for TARGET_MODE == "barrier"
    TARGET_HORIZON = 48                  # candles a barrier label may look ahead (also the backtest embargo)
    ADX_RANGING_THRESHOLD = 15           # v5.1: Lowered from 20 â€” H1 ADX 15-20 is weak trend not pure ranging
                                         # Combined with H1_ADX usage in filter, this is more accurate
    DXY_TICKER = "DX-Y.NYB"

    # Feature Drift Detection
    DRIFT_DETECTION_ENABLED = True
    DRIFT_WINDOW = 100                   # Rolling window for mean/std monitoring
    DRIFT_THRESHOLD_ZSCORE = 3.0         # Alert if feature Z-score > 3

    # =========================================
    # Memory Similarity (Probability Modifier)
    # =========================================
    # Memory now heavily MODIFIES probability to fully learn from losses
    MEMORY_BIAS_SCALE = 0.50             # Max probability adjustment (Â±50% penalty for bad setups)
    MEMORY_SIMILARITY_THRESHOLD = 50     # Apply bias if similarity > 50%
    MEMORY_HARD_BLOCK_THRESHOLD = 90     # If similarity > 90%, block the trade completely

    # =========================================
    # Telegram Notifications
    # =========================================
    TELEGRAM_ENABLED = False             # Set to True after running setup_telegram.py
    TELEGRAM_ENV_FILE = ".env"           # Credentials file (generated by setup script)

    # Spam Control
    TELEGRAM_MAX_MESSAGES_PER_MINUTE = 5
    TELEGRAM_DAILY_SUMMARY_HOUR = 23    # Hour (UTC) to send daily summary
    TELEGRAM_ALERT_LEVELS = ["TRADE", "CLOSE", "EMERGENCY", "DAILY"]

    # =========================================
    # Logging & Persistence
    # =========================================
    ACTIVE_TRADES_FILE = "active_trades.json"
    TRADING_HISTORY_FILE = "trading_history.csv"
    EXECUTION_QUALITY_LOG = "execution_quality.log"
    REJECTED_TRADES_LOG = "rejected_trades.log"
    LOG_FILE = "bot.log"

    # =========================================
    # Deployment
    # =========================================
    HEARTBEAT_INTERVAL_SECONDS = 30      # Check MT5 connection every N seconds

    # v5.2: Weekly Walk-Forward Retraining Schedule
    WEEKLY_RETRAIN_ENABLED = True        # Auto-retrain every week
    WEEKLY_RETRAIN_DAY = 6               # 0=Monday ... 6=Sunday (Sunday = least volatile)
    WEEKLY_RETRAIN_HOUR = 2              # 02:00 UTC (markets closed / low activity)

    # Legacy (kept for backward compatibility)
    TRADING_MODE = "FOREX"
    SYMBOL = "BTCUSD"
    FOREX_RISK_PER_TRADE = 10.0
    OTC_CANDLE_INTERVAL = 60
    OTC_CDP_PORT = 9225


    # =========================================
    # Fix 2 — Counter-trend softening
    # Replaces the hard COUNTER_TREND_H1 block with a soft block:
    # high-confidence signals pass through; low-confidence signals receive a penalty.
    # =========================================
    COUNTER_TREND_XGB_OVERRIDE_THRESHOLD = 0.75   # xgb_prob >= this → allow counter-trend signal through
    COUNTER_TREND_PENALTY = -0.04                  # Score penalty applied when xgb_prob < override threshold

    # =========================================
    # Fix 3 — Pacific session (UTC 22–23)
    # Covers the gap between New York session end and Asia session start.
    # =========================================
    SESSION_PACIFIC = (22, 24)               # UTC hour range (24 wraps to midnight = Asia boundary)
    TRADE_SESSION_PACIFIC = True             # Enable trading during Pacific session
    PACIFIC_POSITION_SIZE_MODIFIER = 0.5     # 50% of normal size — reduced liquidity

    # =========================================
    # Fix 4 — Recalibrated thresholds (post-isotonic-calibration)
    # Isotonic calibration compresses XGB outputs toward 0.5; old thresholds (0.62–0.64)
    # are now unreachable. New values reflect the calibrated probability range (~0.52–0.60).
    # =========================================
    PROB_THRESHOLD_BUY_RANGING       = 0.58  # trend_strength <= 0.25  (was 0.64)
    PROB_THRESHOLD_BUY_TRANSITIONING = 0.57  # 0.25 < trend_strength <= 0.35  (was 0.63)
    PROB_THRESHOLD_BUY_TRENDING      = 0.56  # trend_strength > 0.35  (was 0.62)

    PROB_THRESHOLD_SELL_RANGING       = 0.42  # trend_strength <= 0.25  (was 0.36)
    PROB_THRESHOLD_SELL_TRANSITIONING = 0.43  # 0.25 < trend_strength <= 0.35  (was 0.37)
    PROB_THRESHOLD_SELL_TRENDING      = 0.44  # trend_strength > 0.35  (was 0.38)
