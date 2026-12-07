"""
Local web dashboard for the bot: MT5 status, start/stop, trades, backtests, models, Grok, settings.

    python -m scripts.dashboard            # then open http://127.0.0.1:8050  (or ./dashboard_mac.sh)
"""
import argparse
import sys
import types

if sys.platform != "win32":
    # In this process tradebot.config only needs MT5's timeframe constants. This stub (set before `import tradebot`
    # installs the bridge client) keeps imports from ever waiting on the bridge; the dashboard's own MT5 calls go
    # through a separate client with short timeouts (tradebot/ui/server.py).
    _stub = types.ModuleType("MetaTrader5")
    _stub.TIMEFRAME_M5, _stub.TIMEFRAME_M15, _stub.TIMEFRAME_H1 = 5, 15, 16385
    sys.modules["MetaTrader5"] = _stub

from tradebot.ui.server import BOT, make_server  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8050)
    a = p.parse_args(argv)
    srv = make_server(a.port)
    print(f"Dashboard on http://127.0.0.1:{a.port}  (Ctrl+C to stop; a bot started from it keeps running)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if BOT.status()["running"]:
            print("The bot is still running; stop it from the dashboard's البوت page.")


if __name__ == "__main__":
    main()
