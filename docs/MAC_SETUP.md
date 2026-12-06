# Running the bot on macOS

MetaQuotes' `MetaTrader5` Python package only runs on Windows. On a Mac, the MT5 terminal and a Windows
Python run together under Wine. `scripts/mt5_bridge_server.py` (inside Wine) serves that Python's `MetaTrader5`
on 127.0.0.1, and `tradebot/mt5_bridge.py` (on the Mac) stands in for `import MetaTrader5`. The bot's code is
the same on both systems. On Windows none of this is used.

Backtests, `scripts.train_csv`, `scripts.fetch_dukascopy`, `scripts.daily_review` and the tests need none of it.

## Once (done on Ziad's MacBook on 2026-12-07)

Homebrew's `wine-stable` cask is disabled since 2026-09 (it fails Gatekeeper), and the Windows Python installer
stops halfway under Wine, so: Wine straight from the builds Homebrew used, and python.org's embeddable zip.

```bash
softwareupdate --install-rosetta --agree-to-license      # Apple Silicon only

# Wine (Gcenx builds; check the sha256 GitHub lists for the file)
mkdir -p ~/Applications/wine-dl && cd ~/Applications/wine-dl
curl -LO https://github.com/Gcenx/macOS_Wine_builds/releases/download/11.23/wine-devel-11.23-macos-x64.tar.xz
tar -xf wine-devel-11.23-macos-x64.tar.xz
export WINE="$HOME/Applications/wine-dl/Wine Devel.app/Contents/Resources/wine/bin/wine"
export WINEPREFIX="$HOME/.mt5" WINEDEBUG=-all             # one Wine "PC" for the terminal and its Python
"$WINE" winecfg -v win10

# Windows Python 3.11, embeddable
mkdir -p ~/Applications/mt5-dl && cd ~/Applications/mt5-dl
curl -LO https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip
curl -LO https://bootstrap.pypa.io/get-pip.py
unzip -oq python-3.11.9-embed-amd64.zip -d "$WINEPREFIX/drive_c/Python311"
sed -i '' 's/^#import site/import site/' "$WINEPREFIX/drive_c/Python311/python311._pth"
"$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" get-pip.py
"$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" -m pip install MetaTrader5 rpyc==5.3.1   # rpyc = Mac side's

# MT5 terminal: click through the installer, then log in to the broker account once
curl -LO https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe
"$WINE" mt5setup.exe
```

In the terminal: Tools → Options → Expert Advisors → allow algorithmic trading.

## Every time

```bash
cd ~/Desktop/antigravity-project
./run_bot_mac.sh          # starts the terminal and the bridge under Wine, then the bot
```

The bridge port gives full control of that Wine Python to whoever connects, which is why it listens on
127.0.0.1 only. Never forward or expose it. `MT5_BRIDGE_HOST` / `MT5_BRIDGE_PORT` in `.env` change where the
Mac side looks.
