"""Live time exit: own positions older than Config.MAX_HOLD_BARS M5 candles close through _close_trade."""
from collections import namedtuple
from unittest.mock import MagicMock, patch

import pytest

from tradebot.config import Config
from tradebot.execution.trade_manager import ManagedTrade, TradeManager, TradeState

Position = namedtuple("Position", "ticket symbol magic time")
Tick = namedtuple("Tick", "time bid ask")

NOW = 1_800_000_000  # broker-time epoch
LIMIT = Config.MAX_HOLD_BARS * 5 * 60


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "ACTIVE_TRADES_FILE", str(tmp_path / "active_trades.json"))
    return TradeManager()


def _own_trade(manager, ticket):
    t = ManagedTrade(ticket, "EURUSD", "BUY", 0.01, 1.1, 1.09, 1.11, 1.12, Config.MAGIC_NUMBER)
    t.state = TradeState.OPEN
    manager.active_trades[ticket] = t
    return t


def _run(manager, positions):
    fake_mt5 = MagicMock()
    fake_mt5.positions_get.return_value = tuple(positions)
    fake_mt5.symbol_info_tick.return_value = Tick(NOW, 1.1050, 1.1052)
    with patch.dict("sys.modules", {"MetaTrader5": fake_mt5}), \
            patch.object(TradeManager, "_close_trade") as close:
        manager.check_time_exits("EURUSD")
    fake_mt5.order_send.assert_not_called()
    return close, fake_mt5


def test_old_own_position_is_closed(manager):
    trade = _own_trade(manager, 1)
    close, mt5 = _run(manager, [Position(1, "EURUSD", Config.MAGIC_NUMBER, NOW - LIMIT)])
    close.assert_called_once_with(trade, 1.1050, "TIME_EXIT", mt5)


def test_young_own_position_is_kept(manager):
    _own_trade(manager, 2)
    close, _ = _run(manager, [Position(2, "EURUSD", Config.MAGIC_NUMBER, NOW - LIMIT + 60)])
    close.assert_not_called()


def test_foreign_magic_is_never_touched(manager):
    _own_trade(manager, 3)  # even if the ticket were tracked, a foreign magic must be skipped
    close, _ = _run(manager, [Position(3, "EURUSD", Config.MAGIC_NUMBER + 1, NOW - 10 * LIMIT)])
    close.assert_not_called()
