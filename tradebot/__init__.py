try:
    import MetaTrader5  # noqa: F401  Windows: the real package
except ImportError:  # macOS/Linux: MT5 under Wine, reached through the bridge (tradebot/mt5_bridge.py)
    import sys
    from tradebot.mt5_bridge import RemoteMT5
    sys.modules["MetaTrader5"] = RemoteMT5()
