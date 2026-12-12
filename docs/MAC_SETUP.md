# Running the bot on macOS

MetaQuotes' `MetaTrader5` Python package only runs on Windows. On a Mac, the MT5 terminal and a Windows
Python run together under Wine. `scripts/mt5_bridge_server.py` (inside Wine) serves that Python's `MetaTrader5`
on 127.0.0.1, and `tradebot/mt5_bridge.py` (on the Mac) stands in for `import MetaTrader5`. The bot's code is
the same on both systems. On Windows none of this is used.

Backtests, `scripts.train_csv`, `scripts.fetch_dukascopy`, `scripts.daily_review` and the tests need none of it.

## Once (done on Ziad's MacBook on 2026-12-07)

What did not work, so nobody retries it: Homebrew's `wine-stable` cask (disabled since 2026-09, fails Gatekeeper);
the Windows Python installer under Wine (stops halfway); `mt5setup.exe` under Wine 11 (exits without installing);
`terminal64.exe` under Wine 11 (closes silently); numpy 2 under MetaQuotes' Wine 10 (needs `ucrtbase.crealf`).

What works: MetaQuotes' own notarized Mac package, unpacked (not installed). It holds their Wine 10 build and
the whole `MetaTrader 5` folder, which run as is in a Wine prefix of our own, next to python.org's embeddable Python.

```bash
softwareupdate --install-rosetta --agree-to-license      # Apple Silicon only

mkdir -p ~/Applications/mt5-pkg && cd ~/Applications/mt5-pkg
curl -LO https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/MetaTrader5.pkg.zip   # ~480 MB
unzip -oq MetaTrader5.pkg.zip && pkgutil --check-signature "MetaTrader 5.pkg"                  # MetaQuotes, notarized
pkgutil --expand-full "MetaTrader 5.pkg" expanded
APP="$PWD/expanded/MetaTrader5.pkg/Payload/MetaTrader 5.app/Contents"
export WINE="$APP/SharedSupport/wine/bin/wine64" WINEPREFIX="$HOME/.mt5mq" WINEDEBUG=-all
"$WINE" wineboot -i
unzip -oq "$APP/Resources/payload" "MetaTrader 5/*" -d "$WINEPREFIX/drive_c/Program Files/"

# Windows Python 3.11, embeddable
curl -LO https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip
curl -LO https://bootstrap.pypa.io/get-pip.py
unzip -oq python-3.11.9-embed-amd64.zip -d "$WINEPREFIX/drive_c/Python311"
sed -i '' 's/^#import site/import site/' "$WINEPREFIX/drive_c/Python311/python311._pth"
"$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" get-pip.py
"$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" -m pip install MetaTrader5 "numpy<2" rpyc==5.3.1
```

Then start the terminal once (`./run_bot_mac.sh --terminal-only`), let it update and restart, log in to the
broker account, and allow algorithmic trading (Tools → Options → Expert Advisors, and the Algo Trading button).

## Every time

```bash
cd ~/Desktop/antigravity-project
./run_bot_mac.sh          # starts the terminal and the bridge under Wine, then the bot
```

The bridge port gives full control of that Wine Python to whoever connects, which is why it listens on
127.0.0.1 only. Never forward or expose it. `MT5_BRIDGE_HOST` / `MT5_BRIDGE_PORT` in `.env` change where the
Mac side looks.
