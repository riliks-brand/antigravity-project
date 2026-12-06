# Elite MT5 Trading Bot (XGBoost + Random Forest Ensemble)

Automated multi-symbol MT5 trading bot (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `US30`) using XGBoost + Random Forest voting, Smart Money Concepts, candlestick/chart patterns, and ATR/Smart-Exit trade management.

## Layout

```
antigravity/         the bot as a package
  config.py          settings (secrets come from .env)
  data/              MT5 candles, macro context, news filter
  features/          indicators, multi-timeframe context, candle/chart patterns, divergence
  models/            XGBoost, Random Forest, model registry, ensemble voting
  execution/         MT5 orders, trade manager, smart exit, Telegram notifier
scripts/             entry points: main (live bot), train_offline, monitor_xgb_fix, setup_telegram
artifacts/           trained models (.joblib)
docs/                project documentation and specs
tests/               pytest suite (runs without MT5 off Windows)
```

## Setup

1. `pip install -r requirements.txt` (MetaTrader5 installs on Windows only).
2. Copy `.env.example` to `.env` and fill in the MT5 login and Telegram values.

## Commands (run from the repository root)

```powershell
pytest tests/ -q                     # test suite
python -m scripts.monitor_xgb_fix    # prediction distribution report
python -m scripts.train_offline      # retrain models (MT5 terminal open, Windows)
python -m scripts.main               # live bot (or run_bot.ps1)
```

Start with [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) for architecture, status and known bugs. The multi-timeframe look-ahead leak it lists is fixed; the trained models in `artifacts/` predate that fix and should be retrained.
