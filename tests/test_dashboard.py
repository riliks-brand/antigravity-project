"""Dashboard JSON API: a real server on a free port, files in a temp folder, MT5 mocked."""
import http.client
import json
import os
import pickle
import sys
import threading
import time

import pytest

from tradebot.ui import server

SECRET = "sk-very-secret-value-123"


class Boom:
    """Unpickling this writes a marker file: proof that something loaded the pickle."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", str(tmp_path))
    monkeypatch.setattr(server, "BOT", server.Bot())
    monkeypatch.setattr(server, "JOBS", server.Jobs())
    monkeypatch.setattr(server, "mt5_status", lambda: {"connected": False, "reason": "bridge"})  # never the real bridge
    srv = server.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], tmp_path
    server.BOT.stop(wait=2)
    srv.shutdown()
    srv.server_close()


def call(port, method, url, body=None, host=None, origin="same", ctype="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if origin:
        headers["Origin"] = f"http://127.0.0.1:{port}" if origin == "same" else origin
    if body is not None:
        headers["Content-Type"] = ctype
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
    c.request(method, url, body=body, headers=headers)
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    return r.status, (json.loads(data) if data.startswith(("{", "[")) else data)


def test_host_header_and_origin_guard(app):
    port, _ = app
    assert call(port, "GET", "/api/settings", host="evil.example:8050")[0] == 421
    assert call(port, "GET", "/api/settings", host=f"localhost:{port}")[0] == 200
    assert call(port, "POST", "/api/bot/stop", {}, origin="http://evil.example")[0] == 403
    assert call(port, "POST", "/api/bot/stop", {}, origin=None)[0] == 403
    assert call(port, "POST", "/api/bot/stop", b"x=1", ctype="application/x-www-form-urlencoded")[0] == 415
    assert call(port, "GET", "/")[0] == 200
    assert call(port, "GET", "/static/../server.py")[0] == 404


def test_trade_stats_from_history(app):
    port, root = app
    (root / "trading_history.csv").write_text(
        "close_time,symbol,direction,volume,entry_price,close_price,pnl,close_reason,session\n"
        "2026-12-01T10:00:00,EURUSD,BUY,0.01,1.1,1.101,2.5,TP1,London\n"
        "2026-12-01T12:00:00,EURUSD,SELL,0.01,1.1,1.101,-1.0,SL,London\n"
        "2026-12-02T09:00:00,XAUUSD,BUY,0.01,2000,2001,1.5,TP1,New York\n")
    code, d = call(port, "GET", "/api/trades")
    assert code == 200 and d["stats"]["trades"] == 3 and d["stats"]["pnl_total"] == 3.0
    assert d["stats"]["win_rate"] == 0.67 and d["symbols"] == ["EURUSD", "XAUUSD"]
    assert [p["v"] for p in d["equity"]] == [2.5, 1.5, 3.0]
    _, d = call(port, "GET", "/api/trades?symbol=EURUSD&direction=SELL")
    assert d["stats"]["trades"] == 1 and d["rows"][0]["pnl"] == -1.0


def test_models_are_listed_without_unpickling(app, monkeypatch):
    port, root = app
    marker = root / "pwned"
    (root / "artifacts").mkdir()
    (root / "artifacts" / "xgb_model_EURUSD.joblib").write_bytes(pickle.dumps(Boom(str(marker))))
    (root / "artifacts" / "rf_scaler_universal.joblib").write_bytes(b"junk")
    monkeypatch.setattr(pickle, "load", lambda *a, **k: pytest.fail("pickle.load called"))
    code, d = call(port, "GET", "/api/models")
    assert code == 200 and not marker.exists()
    by = {m["file"]: m for m in d["models"]}
    assert by["xgb_model_EURUSD.joblib"]["symbol"] == "EURUSD" and by["xgb_model_EURUSD.joblib"]["family"] == "xgb"
    assert by["rf_scaler_universal.joblib"]["part"] == "scaler"


def test_settings_never_contain_secrets(app):
    port, root = app
    (root / ".env").write_text(f"XAI_API_KEY={SECRET}\nMT5_PASSWORD={SECRET}-pw\nMT5_LOGIN=5551234\nGROK_WEBHOOK_TOKEN=\n")
    code, d = call(port, "GET", "/api/settings")
    raw = json.dumps(d)
    assert code == 200 and SECRET not in raw and "5551234" not in raw
    assert d["env"]["XAI_API_KEY"] is True and d["env"]["MT5_PASSWORD"] is True
    assert d["env"]["GROK_WEBHOOK_TOKEN"] is bool(os.getenv("GROK_WEBHOOK_TOKEN"))
    for url in ("/api/grok", "/api/overview"):
        assert SECRET not in json.dumps(call(port, "GET", url)[1])


def wait_job(jid, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        j = server.JOBS.get(jid)
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    pytest.fail("job did not finish")


def test_job_runner_with_dummy_command(app):
    port, _ = app
    jid = server.JOBS.start("x", [sys.executable, "-c", "print('hello'); print('world')"])
    j = wait_job(jid)
    assert j["status"] == "done" and j["output"] == "hello\nworld"
    code, d = call(port, "GET", f"/api/jobs/{jid}")
    assert code == 200 and d["output"] == "hello\nworld"
    jid = server.JOBS.start("y", [sys.executable, "-c", "import sys; sys.exit(3)"])
    assert wait_job(jid)["status"] == "failed"


def test_one_job_of_a_kind_at_a_time(app):
    jid = server.JOBS.start("slow", [sys.executable, "-c", "import time; time.sleep(1)"])
    assert server.JOBS.start("slow", [sys.executable, "-c", "pass"]) is None
    wait_job(jid)


def test_backtest_output_saved_with_verdict(app):
    _, root = app
    report = {"symbol": "EURUSD", "model": {"trades": 10, "expectancy_R": -0.1, "profit_factor": float("inf")}}
    out = (json.dumps(report, indent=2) + "\n\nVERDICT: NO EDGE: loses money after costs.").splitlines()
    server.save_backtest({"id": "abcdef012345", "started": time.time(), "returncode": 0, "output": out, "meta": {"symbol": "EURUSD", "csv": "data/x.csv"}})
    runs = server.list_backtests()
    assert runs[0]["level"] == "none" and runs[0]["report"]["model"]["trades"] == 10
    assert runs[0]["report"]["model"]["profit_factor"] is None  # inf is not valid JSON
    assert (root / "data" / "backtests" / "abcdef012345.json").exists()


def test_backtest_request_validation(app):
    port, root = app
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "EURUSD_M5.csv").write_text("time,open,high,low,close\n")
    assert call(port, "POST", "/api/backtests", {"csv": "../etc/passwd", "symbol": "EURUSD", "spread": 0.0001})[0] == 400
    assert call(port, "POST", "/api/backtests", {"csv": "data/EURUSD_M5.csv", "symbol": "EUR;rm", "spread": 0.0001})[0] == 400
    assert call(port, "POST", "/api/backtests", {"csv": "data/EURUSD_M5.csv", "symbol": "EURUSD", "spread": "x"})[0] == 400


def account(mode, login=5551234):
    return {"connected": True, "login": login, "server": "Broker-Server", "trade_mode": mode, "positions": []}


def test_bot_start_needs_typed_login_on_real_account(app, monkeypatch):
    port, root = app
    monkeypatch.setattr(server, "BOT_CMD", [sys.executable, "-c", "import time; print('dummy bot', flush=True); time.sleep(60)"])
    monkeypatch.setattr(server, "mt5_status", lambda: account(2))
    code, d = call(port, "POST", "/api/bot/start", {})
    assert code == 403 and d["need_confirm"] and not server.BOT.status()["running"]
    assert call(port, "POST", "/api/bot/start", {"confirm": "5551235"})[0] == 403
    code, d = call(port, "POST", "/api/bot/start", {"confirm": "5551234"})
    assert code == 200 and d["running"]
    assert call(port, "POST", "/api/bot/start", {"confirm": "5551234"})[0] == 409  # already running
    time.sleep(0.5)
    _, d = call(port, "GET", "/api/bot")
    assert d["running"] and "dummy bot" in d["log"] and (root / "logs" / "bot.log").exists()
    code, d = call(port, "POST", "/api/bot/stop", {})
    assert code == 200 and d["stopped"] and not d["running"]


def test_bot_start_on_demo_is_one_click_and_refused_without_mt5(app, monkeypatch):
    port, _ = app
    monkeypatch.setattr(server, "BOT_CMD", [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(server, "mt5_status", lambda: {"connected": False, "reason": "bridge"})
    assert call(port, "POST", "/api/bot/start", {})[0] == 409
    monkeypatch.setattr(server, "mt5_status", lambda: account(0))
    code, d = call(port, "POST", "/api/bot/start", {})
    assert code == 200 and d["running"]
    assert call(port, "POST", "/api/bot/stop", {})[1]["stopped"]


def test_mt5_status_times_out_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(server, "_read_mt5", lambda: time.sleep(3))
    monkeypatch.setattr(server, "_mt5_last", [0.0, None])
    monkeypatch.setattr(server, "_mt5_lock", threading.Lock())
    t = time.time()
    out = server.mt5_status(timeout=0.3)
    assert time.time() - t < 1 and out["connected"] is False and out["reason"] == "timeout"
