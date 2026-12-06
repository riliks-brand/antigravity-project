# Running the bot on macOS

MetaQuotes' `MetaTrader5` Python package only runs on Windows. On a Mac, the MT5 terminal and a Windows
Python run together under Wine. `scripts/mt5_bridge_server.py` (inside Wine) serves that Python's `MetaTrader5`
on 127.0.0.1, and `tradebot/mt5_bridge.py` (on the Mac) stands in for `import MetaTrader5`. The bot's code is
the same on both systems. On Windows none of this is used.

Backtests, `scripts.train_csv`, `scripts.fetch_dukascopy`, `scripts.daily_review` and the tests need none of it.

## Once

```bash
softwareupdate --install-rosetta --agree-to-license      # Apple Silicon only
brew install --cask --no-quarantine wine-stable
export WINEPREFIX="$HOME/.mt5"                            # one Wine "PC" for the terminal and its Python

curl -LO https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe
wine mt5setup.exe                                         # install, then log in to the broker account once

curl -LO https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
wine python-3.11.9-amd64.exe /quiet InstallAllUsers=1 PrependPath=1
wine python -m pip install MetaTrader5 rpyc==5.3.1        # rpyc must match the Mac side (requirements.txt)
```

In the terminal: Tools → Options → Expert Advisors → allow algorithmic trading.

## Every time

```bash
cd ~/Desktop/antigravity-project
export WINEPREFIX="$HOME/.mt5"
wine "C:\\Program Files\\MetaTrader 5\\terminal64.exe" &   # terminal open and logged in
wine python scripts/mt5_bridge_server.py &               # prints "MT5 bridge on 127.0.0.1:18812"
.venv/bin/python -m scripts.main
```

The bridge port gives full control of that Wine Python to whoever connects, which is why it listens on
127.0.0.1 only. Never forward or expose it. `MT5_BRIDGE_HOST` / `MT5_BRIDGE_PORT` in `.env` change where the
Mac side looks.
