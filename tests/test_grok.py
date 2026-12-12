"""Grok can only veto a trade, is asked at most once per window, and never stops trading when it fails."""
import datetime

import pandas as pd

from tradebot.ai.grok import MarketGuard
from tradebot.config import Config

NOW = datetime.datetime(2026, 12, 4, 13, 0)
EVENTS = [{"time": "13:30 UTC", "currency": "USD", "event": "Non-Farm Payrolls", "minutes_until": 30}]


def _guard(answer, monkeypatch, clock=lambda: 0.0):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(Config, "AI_GUARD_ENABLED", True)
    calls = []

    def ask(system, user):
        calls.append(user)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return MarketGuard(ask=ask, clock=clock), calls


def test_avoid_blocks_and_passes_events(monkeypatch):
    g, calls = _guard({"risk": "avoid", "reason": "NFP in 30 minutes"}, monkeypatch)
    blocked, reason = g.check("EURUSD", NOW, EVENTS)
    assert blocked and "NFP" in reason and "Non-Farm Payrolls" in calls[0]


def test_caution_and_normal_do_not_block(monkeypatch):
    for risk in ("caution", "normal", "something odd"):
        g, _ = _guard({"risk": risk, "reason": "x"}, monkeypatch)
        assert g.check("EURUSD", NOW, [])[0] is False


def test_failure_lets_trade_through(monkeypatch):
    g, _ = _guard(TimeoutError("down"), monkeypatch)
    assert g.check("EURUSD", NOW, EVENTS) == (False, "AI guard unavailable")


def test_cached_per_symbol_until_ttl(monkeypatch):
    t = [0.0]
    g, calls = _guard({"risk": "normal"}, monkeypatch, clock=lambda: t[0])
    g.check("EURUSD", NOW, []); g.check("EURUSD", NOW, []); g.check("XAUUSD", NOW, [])
    assert len(calls) == 2
    t[0] = Config.AI_GUARD_TTL_MIN * 60 + 1
    g.check("EURUSD", NOW, [])
    assert len(calls) == 3


def test_off_without_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    calls = []
    g = MarketGuard(ask=lambda s, u: calls.append(u) or {"risk": "avoid"})
    assert g.check("EURUSD", NOW, EVENTS) == (False, "AI guard off") and not calls


def test_review_stats_from_trade_log():
    from scripts.daily_review import day_stats
    t = pd.DataFrame({"symbol": ["EURUSD", "EURUSD", "XAUUSD"], "direction": ["BUY", "SELL", "BUY"],
                      "pnl": [2.0, -1.0, -3.0], "session": ["London", "London", "New York"],
                      "close_reason": ["TP1", "SL", "SL"]})
    s = day_stats(t)
    assert s["trades"] == 3 and s["pnl_total"] == -2.0 and s["win_rate"] == 0.33
    assert s["by_close_reason"]["SL"]["trades"] == 2 and s["by_symbol"]["XAUUSD"]["pnl"] == -3.0


def test_review_webhook_posts_stats_with_bearer(monkeypatch):
    import http.server, json, threading
    got = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got["auth"] = self.headers["Authorization"]
            got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    monkeypatch.setenv("GROK_WEBHOOK_URL", f"http://127.0.0.1:{srv.server_port}/hook")
    monkeypatch.setenv("GROK_WEBHOOK_TOKEN", "test-token")
    from tradebot.ai import grok
    assert grok.webhook_available()
    assert grok.send_review_webhook({"trades": 3, "pnl_total": -1.5}) == 200
    srv.server_close()
    assert got["auth"] == "Bearer test-token"
    assert got["body"]["event"] == "trading_daily_review" and got["body"]["stats"]["trades"] == 3
    assert "Egyptian Arabic" in got["body"]["instructions"]
