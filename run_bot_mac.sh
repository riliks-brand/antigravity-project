#!/bin/bash
# macOS: MT5 terminal + bridge under Wine, then the bot. Setup once: docs/MAC_SETUP.md
set -e
cd "$(dirname "$0")"
export WINEPREFIX="${WINEPREFIX:-$HOME/.mt5}" WINEDEBUG=-all
WINE="${WINE:-$HOME/Applications/wine-dl/Wine Devel.app/Contents/Resources/wine/bin/wine}"
TERMINAL="$(find "$WINEPREFIX/drive_c" -iname terminal64.exe -print -quit)"
[ -n "$TERMINAL" ] || { echo "MT5 terminal not installed in $WINEPREFIX, see docs/MAC_SETUP.md"; exit 1; }

pgrep -qf terminal64.exe || { "$WINE" "$TERMINAL" >/dev/null 2>&1 & sleep 20; }
pgrep -qf mt5_bridge_server || { "$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" scripts/mt5_bridge_server.py & sleep 5; }
exec .venv/bin/python -m scripts.main
