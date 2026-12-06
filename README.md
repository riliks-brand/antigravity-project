# Elite MT5 Trading Bot (XGBoost + Random Forest Ensemble)

Automated multi-symbol MT5 trading bot (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `US30`) using XGBoost + Random Forest dynamic voting, Smart Money Concepts (SMC), candlestick/chart pattern detection, and ATR/Smart-Exit trade management.

## Start Here

For the complete project status, implementation history, test results, setup traps, and the full list of **trade accuracy & directional bias bugs** to fix next, read:

- **[PROJECT_DOCUMENTATION.md](./PROJECT_DOCUMENTATION.md)** — Master onboarding, architecture, status, known bugs & next-step roadmap.

### Supporting Documentation
- [XGBOOST_FIX_v6.1_SUMMARY.md](./XGBOOST_FIX_v6.1_SUMMARY.md) — v6.1 calibration & 3-way split fix summary
- [RETRAIN_INSTRUCTIONS.md](./RETRAIN_INSTRUCTIONS.md) — Retraining workflow & verification checklist
- [MONITOR_USAGE.md](./MONITOR_USAGE.md) — Guide for `monitor_xgb_fix.py`
- [.kiro/specs/](./.kiro/specs/) — Detailed specs (`xgboost-buy-bias-fix`, `bot-performance-trading-fix`, `data-loader-candle-limit-fix`)
- [HANDOVER.md](./HANDOVER.md) — Historical May 6–7 handover (superseded by `PROJECT_DOCUMENTATION.md`)

## Quick Commands

```powershell
# Run automated test suite (89 tests)
pytest tests/ -q

# Inspect XGBoost / ensemble prediction distribution
python monitor_xgb_fix.py

# Retrain models (requires MT5 terminal open on Windows)
python train_offline.py

# Run live bot on MT5
python main.py
```

> **Note:** Check `PROJECT_DOCUMENTATION.md` Section 5 before running `run_bot.ps1` (the local `venv` on Python 3.13 is missing `xgboost`; the project runs on Python 3.8 or a freshly built `venv` from `requirements.txt`).
