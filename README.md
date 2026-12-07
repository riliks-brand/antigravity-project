# Elite MT5 Trading Bot (XGBoost + Random Forest Ensemble)

Automated multi-symbol MT5 trading bot (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `US30`) using XGBoost + Random Forest voting, Smart Money Concepts, candlestick/chart patterns, and ATR/Smart-Exit trade management.

## Layout

```
tradebot/            the bot as a package
  config.py          settings (secrets come from .env)
  data/              MT5 candles, macro context, news filter
  features/          indicators, multi-timeframe context, candle/chart patterns, divergence
  models/            XGBoost, Random Forest, model registry, ensemble voting
  execution/         MT5 orders, trade manager, smart exit, Telegram notifier
  backtest/          walk-forward signals + trade simulator with spread and commission
scripts/             entry points: main (live bot), backtest, train_offline, train_csv, monitor_xgb_fix, setup_telegram
artifacts/           trained models (.joblib)
docs/                project documentation and specs
tests/               pytest suite (runs without MT5 off Windows)
```

## Setup

1. `pip install -r requirements.txt` (MetaTrader5 installs on Windows only).
2. Copy `.env.example` to `.env` and fill in the MT5 login and Telegram values.
3. macOS or Linux: the live bot reaches MT5 under Wine through a small bridge, see `docs/MAC_SETUP.md`. Everything else runs as is.

## Commands (run from the repository root)

```powershell
pytest tests/ -q                     # test suite
python -m scripts.backtest --mt5 100000 --symbol EURUSD --spread 0.00012   # honest backtest (or --csv file)
python -m scripts.monitor_xgb_fix    # prediction distribution report
python -m scripts.train_offline      # retrain models (MT5 terminal open, Windows)
python -m scripts.train_csv --csv data/EURUSD_M5.csv --symbol EURUSD   # retrain one symbol from a CSV, any OS (macOS too)
python -m scripts.main               # live bot (or run_bot.ps1)
```

Start with [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) for architecture, status and known bugs. The multi-timeframe look-ahead leak it lists is fixed; the trained models in `artifacts/` predate that fix and should be retrained.

## Dashboard

A local web page (Arabic) that runs everything from the browser: MT5 status and account (DEMO/REAL), start/stop
the bot, trade stats, backtests with their verdict, model retraining from a CSV, the Grok daily review, settings.

```bash
./dashboard_mac.sh                   # or: .venv/bin/python -m scripts.dashboard, then open http://127.0.0.1:8050
```

It listens on 127.0.0.1 only and never shows a `.env` value, only whether it is set. Starting the bot on a REAL
account asks for the account number. The bot it starts writes to `logs/bot.log` and keeps running if the
dashboard closes; stop it from the البوت page. Backtest results are kept in `data/backtests/`. Code: `tradebot/ui/`.

## Backtest before trusting any number

`scripts/backtest.py` retrains the model walk-forward (it never sees the week it trades), fills at the next
candle's open, pays the spread on entry and exit, counts a candle that touches both stop and target as a loss,
and compares the result with random entries using the same exits. It replays the XGBoost signal only, not the
RF vote or the live filters. Its VERDICT line says whether there is an edge after costs.
