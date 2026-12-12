#!/bin/bash
# macOS: MT5 terminal + bridge under MetaQuotes' Wine, then the bot. Setup once: docs/MAC_SETUP.md
#   ./run_bot_mac.sh                  terminal, bridge, bot
#   ./run_bot_mac.sh --terminal-only  terminal and bridge, no bot (first login, connection checks)
set -e
cd "$(dirname "$0")"
export WINEPREFIX="${WINEPREFIX:-$HOME/.mt5mq}" WINEDEBUG=-all
WINE="${WINE:-$HOME/Applications/mt5-pkg/expanded/MetaTrader5.pkg/Payload/MetaTrader 5.app/Contents/SharedSupport/wine/bin/wine64}"
TERMINAL="$WINEPREFIX/drive_c/Program Files/MetaTrader 5/terminal64.exe"
[ -f "$TERMINAL" ] || { echo "MT5 terminal not installed in $WINEPREFIX, see docs/MAC_SETUP.md"; exit 1; }

pgrep -qf terminal64.exe || { "$WINE" "$TERMINAL" >/dev/null 2>&1 & sleep 20; }
pgrep -qf mt5_bridge_server || { "$WINE" "$WINEPREFIX/drive_c/Python311/python.exe" scripts/mt5_bridge_server.py >/dev/null 2>&1 & }
for _ in $(seq 60); do nc -z 127.0.0.1 18812 2>/dev/null && break; sleep 1; done
nc -z 127.0.0.1 18812 || { echo "bridge did not start"; exit 1; }
[ "$1" = "--terminal-only" ] && { echo "terminal and bridge running"; exit 0; }
exec .venv/bin/python -m scripts.main
