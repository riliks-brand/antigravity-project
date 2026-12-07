"""
MetaTrader5 off Windows. The official package only runs on Windows, so on macOS (or Linux) MT5 and a Windows
Python run together under Wine, scripts/mt5_bridge_server.py serves that Python's MetaTrader5 module on
localhost, and this module stands in for `import MetaTrader5` here. The bot's code is the same on both systems.
Setup: docs/MAC_SETUP.md.
"""
import datetime
import os
import types

HOST = os.getenv("MT5_BRIDGE_HOST", "127.0.0.1")
PORT = int(os.getenv("MT5_BRIDGE_PORT", "18812"))


def _seconds(v):
    """MT5 takes dates as datetime or epoch seconds; seconds cross the bridge as plain ints. Naive = UTC, as in MT5."""
    if isinstance(v, datetime.datetime):
        return int((v if v.tzinfo else v.replace(tzinfo=datetime.timezone.utc)).timestamp())
    return v


def _connect():
    import rpyc
    conn = rpyc.classic.connect(HOST, PORT)
    conn._config["sync_request_timeout"] = 180  # initialize() under Wine can take longer than RPyC's default 30 s
    return conn


class RemoteMT5(types.ModuleType):
    """Connects on first use, so importing the bot never needs the bridge (backtests and tests run without it)."""

    def __init__(self, connect=None):
        super().__init__("MetaTrader5")
        self._connect = connect or _connect
        self._mod = self._conn = None
        self._connecting = False

    def __getattr__(self, name):
        # RPyC resolves remote classes such as MetaTrader5.TradePosition through sys.modules["MetaTrader5"], which is
        # this object: answering "no such attribute" while connecting, and for classes, makes it build plain proxies.
        if name.startswith("_") or self._connecting:
            raise AttributeError(name)
        if self._mod is None:
            self._connecting = True
            try:
                self._conn = self._connect()
                self._mod = self._conn.modules.MetaTrader5
            finally:
                self._connecting = False
        attr = getattr(self._mod, name)
        if isinstance(attr, type):
            raise AttributeError(name)
        if not callable(attr):
            return attr  # constants are ints and arrive as ints

        def arg(v):
            if isinstance(v, dict):  # order_send's request: MT5's C code needs a real dict on its side, not a proxy
                return self._conn.builtins.dict({k: _seconds(x) for k, x in v.items()})
            return _seconds(v)

        def call(*args, **kwargs):
            out = attr(*map(arg, args), **{k: arg(v) for k, v in kwargs.items()})
            if out.__class__.__name__ == "ndarray":  # candle arrays: copy over once, not row by row through the proxy
                from rpyc.utils.classic import obtain
                return obtain(out)
            return out  # positions, ticks, symbol info: proxies that read like the real namedtuples
        return call
