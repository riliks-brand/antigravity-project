"""The bridge against a real RPyC server serving a fake MetaTrader5 module (no MT5 or Wine needed)."""
import collections
import datetime
import threading
import types

import numpy as np
import pytest

rpyc = pytest.importorskip("rpyc")
from rpyc.utils.server import ThreadedServer  # noqa: E402

from tradebot.mt5_bridge import RemoteMT5  # noqa: E402


@pytest.fixture
def remote(monkeypatch):
    fake = types.ModuleType("MetaTrader5")
    fake.TIMEFRAME_M5 = 5
    fake.seen = []
    Position = collections.namedtuple("TradePosition", "ticket symbol profit")

    def copy_rates_from(symbol, tf, date_from, count):
        fake.seen.append(date_from)
        return np.array([(1735689600, 1.1, 1.2, 1.0, 1.15, 10)] * count,
                        dtype=[("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"), ("tick_volume", "<u8")])

    fake.copy_rates_from = copy_rates_from
    fake.order_send = lambda request: type(request) is dict and request["volume"] == 0.01
    fake.positions_get = lambda symbol=None: (Position(7, symbol, 1.5),)
    monkeypatch.setitem(__import__("sys").modules, "MetaTrader5", fake)  # what the server side imports
    fake.TradePosition = Position
    Position.__module__ = "MetaTrader5"  # like the real package: RPyC looks the class up by this name

    server = ThreadedServer(rpyc.SlaveService, hostname="127.0.0.1", port=0,
                            protocol_config={"allow_all_attrs": True, "allow_pickle": True})
    threading.Thread(target=server.start, daemon=True).start()
    conns = []
    mt5 = RemoteMT5(connect=lambda: conns.append(rpyc.classic.connect("127.0.0.1", server.port)) or conns[-1])
    yield mt5, fake
    for c in conns:
        c.close()
    server.close()


def test_constants_candles_dates_and_positions(remote):
    mt5, fake = remote
    assert mt5.TIMEFRAME_M5 == 5
    rates = mt5.copy_rates_from("EURUSD", mt5.TIMEFRAME_M5, datetime.datetime(2025, 1, 1), 3)
    assert not isinstance(rates, rpyc.core.netref.BaseNetref)  # copied over, not a proxy
    assert rates["close"].tolist() == [1.15] * 3
    assert fake.seen == [1735689600]  # naive datetime sent as UTC epoch seconds
    pos = mt5.positions_get(symbol="EURUSD")
    assert mt5.order_send({"action": 1, "symbol": "EURUSD", "volume": 0.01}) is True  # arrives as a real dict
    assert pos[0].ticket == 7 and pos[0].symbol == "EURUSD" and pos[0].profit == 1.5


def test_import_needs_no_bridge():
    mt5 = RemoteMT5(connect=lambda: (_ for _ in ()).throw(ConnectionRefusedError()))
    with pytest.raises(ConnectionRefusedError):
        mt5.initialize()  # fails only when used, so backtests and tests import fine without it
