"""
Local dashboard: a stdlib HTTP server with JSON endpoints and one static page (tradebot/ui/static/).

    python -m scripts.dashboard          # http://127.0.0.1:8050

Listens on 127.0.0.1 only. Requests whose Host is not 127.0.0.1/localhost on our port are refused (DNS rebinding),
and POSTs need a JSON body from our own origin. No .env value ever leaves this process, only "set / not set".
"""
import concurrent.futures
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PY = os.path.join(ROOT, ".venv", "bin", "python") if os.path.exists(os.path.join(ROOT, ".venv", "bin", "python")) else sys.executable
BOT_CMD = [PY, "-u", "-m", "scripts.main"]  # tests replace this with a dummy command
ENV_KEYS = ["MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
            "XAI_API_KEY", "XAI_MODEL", "GROK_WEBHOOK_URL", "GROK_WEBHOOK_TOKEN"]
SYMBOL_RE = re.compile(r"^[A-Za-z0-9.]{3,12}$")
ID_RE = re.compile(r"^[0-9a-f]{8,32}$")


def path(*parts):
    return os.path.join(ROOT, *parts)


def clean(o):
    """JSON-safe: numpy scalars to Python, inf/NaN to None (JSON.parse rejects Infinity)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def env_status():
    from dotenv import dotenv_values
    values = dotenv_values(path(".env")) if os.path.exists(path(".env")) else {}
    return {k: bool(values.get(k) or os.getenv(k)) for k in ENV_KEYS}


# ---------------------------------------------------------------- MT5 (read only, never hangs a request)

_mt5 = None
_mt5_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_mt5_lock = threading.Lock()


def _mt5_module():
    global _mt5
    if _mt5 is None:
        if sys.platform == "win32":
            import MetaTrader5 as m
        else:  # our own bridge client with a short RPyC timeout, so a stuck terminal can't hold the worker for 3 min
            from tradebot.mt5_bridge import HOST, PORT, RemoteMT5

            def connect():
                import rpyc
                from rpyc.utils import classic, factory
                return factory.connect(HOST, PORT, classic.SlaveService, config={"sync_request_timeout": 10})
            m = RemoteMT5(connect)
        _mt5 = m
    return _mt5


def _read_mt5():
    m = _mt5_module()
    try:
        # Read only, never initialize(): under Wine a failed attach launches another terminal each time. The bot's own
        # initialize() (same bridge process) is what connects; until then this reports "terminal".
        acc = m.account_info()
        if acc is None:
            return {"connected": False, "reason": "terminal", "error": str(m.last_error())}
        positions = m.positions_get() or ()
        return {
            "connected": True,
            "login": int(acc.login), "server": str(acc.server), "name": str(acc.name),
            "trade_mode": int(acc.trade_mode), "currency": str(acc.currency),
            "balance": float(acc.balance), "equity": float(acc.equity), "margin": float(acc.margin),
            "margin_free": float(acc.margin_free), "profit": float(acc.profit), "leverage": int(acc.leverage),
            "positions": [{"ticket": int(p.ticket), "symbol": str(p.symbol), "type": "BUY" if int(p.type) == 0 else "SELL",
                           "volume": float(p.volume), "price_open": float(p.price_open), "price_current": float(p.price_current),
                           "sl": float(p.sl), "tp": float(p.tp), "profit": float(p.profit), "time": int(p.time)}
                          for p in positions],
        }
    except Exception as e:
        if hasattr(m, "_mod"):
            m._mod = None  # bridge gone: reconnect on the next call
        return {"connected": False, "reason": "bridge", "error": f"{type(e).__name__}: {e}"[:200]}


_mt5_last = [0.0, None]


def mt5_status(timeout=5.0):
    """Cached (4 s when up, 12 s when down), so polling pages share one MT5 call and a dead bridge costs one wait."""
    if _mt5_last[1] is not None and time.time() - _mt5_last[0] < (4 if _mt5_last[1].get("connected") else 12):
        return _mt5_last[1]
    lock = _mt5_lock  # release the lock taken here, even if the module-level one was swapped meanwhile
    if not lock.acquire(blocking=False):
        return _mt5_last[1] or {"connected": False, "reason": "busy", "error": "a previous MT5 call is still running"}
    fut = _mt5_pool.submit(_read_mt5)
    fut.add_done_callback(lambda _: lock.release())
    try:
        out = fut.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        out = {"connected": False, "reason": "timeout", "error": f"MT5 did not answer in {timeout:.0f} s"}
    _mt5_last[:] = [time.time(), out]
    return out


# ---------------------------------------------------------------- background jobs (backtest, train, review)

class Jobs:
    def __init__(self):
        self.jobs, self.lock = {}, threading.Lock()

    def start(self, kind, cmd, on_done=None, meta=None, jid=None):
        with self.lock:
            if any(j["kind"] == kind and j["status"] == "running" for j in self.jobs.values()):
                return None
            jid = jid or uuid.uuid4().hex[:12]
            job = {"id": jid, "kind": kind, "status": "running", "started": time.time(), "ended": None,
                   "returncode": None, "output": [], "meta": meta or {}}
            self.jobs[jid] = job
        threading.Thread(target=self._run, args=(job, cmd, on_done), daemon=True).start()
        return jid

    def _run(self, job, cmd, on_done):
        try:
            # Jobs read CSVs and never need MT5: a closed bridge port makes tradebot.config fall back at once
            # instead of waiting on a busy bridge. The urllib3/LibreSSL warning is noise on macOS's Python.
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "MT5_BRIDGE_PORT": "1", "PYTHONWARNINGS": "ignore:::urllib3"}
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in proc.stdout:
                job["output"].append(line.rstrip("\n"))
                del job["output"][:-2000]
            job["returncode"] = proc.wait()
            if on_done:
                on_done(job)
            job["status"] = "done" if job["returncode"] == 0 else "failed"
        except Exception as e:
            job["output"].append(f"{type(e).__name__}: {e}")
            job["status"] = "failed"
        job["ended"] = time.time()

    def get(self, jid):
        j = self.jobs.get(jid)
        return j and {**j, "output": "\n".join(j["output"][-400:]), "elapsed": (j["ended"] or time.time()) - j["started"]}

    def latest(self, kind):
        js = [j for j in self.jobs.values() if j["kind"] == kind]
        return self.get(max(js, key=lambda j: j["started"])["id"]) if js else None


JOBS = Jobs()


# ---------------------------------------------------------------- backtests

def backtests_dir():
    d = path("data", "backtests")
    os.makedirs(d, exist_ok=True)
    return d


def parse_backtest(output):
    """scripts.backtest prints the JSON report, then a VERDICT line."""
    text = "\n".join(output)
    start, verdict = text.find("{\n"), ""
    m = re.search(r"^VERDICT: (.*)$", text, re.M)
    if m:
        verdict = m.group(1).strip()
    end = text.rfind("}", 0, m.start() if m else len(text))
    report = json.loads(text[start:end + 1]) if start >= 0 and end > start else None
    return report, verdict


def verdict_level(verdict):
    if verdict.startswith("EDGE"):
        return "edge"
    if verdict.startswith("NO PROVEN EDGE"):
        return "maybe"
    if verdict.startswith("NO EDGE"):
        return "none"
    return "notrades" if verdict else "unknown"


def save_backtest(job):
    report, verdict = parse_backtest(job["output"])
    rec = {"id": job["id"], "created": job["started"], "ok": job["returncode"] == 0 and report is not None,
           **job["meta"], "report": report, "verdict": verdict, "level": verdict_level(verdict),
           "seconds": round(time.time() - job["started"])}
    with open(os.path.join(backtests_dir(), job["id"] + ".json"), "w") as f:
        json.dump(clean(rec), f, indent=1)


def list_backtests():
    out = []
    for f in glob.glob(os.path.join(backtests_dir(), "*.json")):
        try:
            with open(f) as fh:
                out.append(json.load(fh))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r.get("created", 0), reverse=True)


def backtest_equity(bid):
    p = os.path.join(backtests_dir(), bid + "_trades.csv")
    if not os.path.exists(p):
        return []
    t = pd.read_csv(p)
    if t.empty or "r" not in t:
        return []
    return [{"t": str(a), "v": round(float(v), 3)} for a, v in zip(t["exit_time"], t["r"].cumsum())]


# ---------------------------------------------------------------- trades, models, settings

def trades_payload(symbol="", direction=""):
    from scripts.daily_review import day_stats
    from tradebot.config import Config
    p = path(Config.TRADING_HISTORY_FILE)
    if not os.path.exists(p):
        return {"stats": {"trades": 0}, "rows": [], "equity": [], "symbols": [], "exists": False}
    df = pd.read_csv(p, parse_dates=["close_time"]).sort_values("close_time")
    symbols = sorted(df["symbol"].dropna().unique().tolist()) if "symbol" in df else []
    if symbol:
        df = df[df["symbol"] == symbol]
    if direction:
        df = df[df["direction"] == direction]
    cols = [c for c in ("close_time", "symbol", "direction", "volume", "entry_price", "close_price", "pnl", "close_reason", "session") if c in df]
    rows = df[cols].tail(500).iloc[::-1].copy()
    rows["close_time"] = rows["close_time"].astype(str).str[:19]
    rows = rows.astype(object).where(rows.notna(), None)
    return clean({"stats": day_stats(df), "rows": rows.to_dict("records"), "symbols": symbols, "exists": True,
                  "equity": [{"t": str(t)[:19], "v": round(float(v), 2)} for t, v in zip(df["close_time"], df["pnl"].cumsum())]})


def models_payload():
    """stat() only: .joblib files are pickles and loading one can run code."""
    out = []
    for f in sorted(glob.glob(path("artifacts", "*.joblib"))):
        name = os.path.basename(f)[:-7]
        m = re.match(r"^(xgb|rf)_(model|scaler|features)(?:_(.+))?$", name)
        st = os.stat(f)
        out.append({"file": os.path.basename(f), "family": m.group(1) if m else "?", "part": m.group(2) if m else "?",
                    "symbol": (m.group(3) or "generic") if m else "?", "mtime": st.st_mtime, "size": st.st_size})
    return out


def csv_files():
    return sorted(os.path.relpath(f, ROOT) for f in glob.glob(path("data", "*.csv")) if not os.path.basename(f).startswith("trades"))


def settings_payload():
    from tradebot.config import Config as C
    micro = C.MICRO_ACCOUNT_MODE
    groups = {
        "risk": {"MICRO_ACCOUNT_MODE": micro,
                 "RISK_TIER_STRONG": C.MICRO_RISK_TIER_STRONG if micro else C.RISK_TIER_STRONG,
                 "RISK_TIER_WEAK": C.MICRO_RISK_TIER_WEAK if micro else C.RISK_TIER_WEAK,
                 "MAX_GLOBAL_RISK_PCT": C.MICRO_MAX_GLOBAL_RISK_PCT if micro else C.MAX_GLOBAL_RISK_PCT,
                 "MAX_DAILY_LOSS_PCT": C.MAX_DAILY_LOSS_PCT,
                 "MAX_CONCURRENT_TRADES": C.MICRO_MAX_CONCURRENT_TRADES if micro else C.MAX_CONCURRENT_TRADES,
                 "COOLDOWN_AFTER_LOSSES": C.COOLDOWN_AFTER_LOSSES},
        "exits": {"SL_ATR_MULT": C.MICRO_SL_ATR_MULT if micro else C.SL_ATR_MULT,
                  "TP1_ATR_MULT": C.MICRO_TP1_ATR_MULT if micro else C.TP1_ATR_MULT,
                  "TP2_ATR_MULT": C.MICRO_TP2_ATR_MULT if micro else C.TP2_ATR_MULT,
                  "SYMBOL_ATR_OVERRIDES": C.SYMBOL_ATR_OVERRIDES, "SMART_EXIT_ENABLED": C.SMART_EXIT_ENABLED},
        "signal": {"PROB_THRESHOLD_BUY": C.PROB_THRESHOLD_BUY, "PROB_THRESHOLD_SELL": C.PROB_THRESHOLD_SELL,
                   "MIN_GLOBAL_SCORE": C.MIN_GLOBAL_SCORE, "ENSEMBLE_ENABLED": C.ENSEMBLE_ENABLED},
        "market": {"SYMBOLS": C.SYMBOLS, "TRADE_ONLY_IN_SESSIONS": C.TRADE_ONLY_IN_SESSIONS,
                   "NEWS_FILTER_ENABLED": C.NEWS_FILTER_ENABLED},
        "ai": {"AI_GUARD_ENABLED": C.AI_GUARD_ENABLED, "AI_GUARD_TTL_MIN": C.AI_GUARD_TTL_MIN,
               "TELEGRAM_ENABLED": C.TELEGRAM_ENABLED},
    }
    return clean({"config": groups, "env": env_status(), "env_file": os.path.exists(path(".env"))})


def grok_payload():
    env = env_status()
    return {"xai": env["XAI_API_KEY"], "webhook": env["GROK_WEBHOOK_URL"] and env["GROK_WEBHOOK_TOKEN"],
            "webhook_url": env["GROK_WEBHOOK_URL"], "webhook_token": env["GROK_WEBHOOK_TOKEN"],
            "telegram": env["TELEGRAM_BOT_TOKEN"] and env["TELEGRAM_CHAT_ID"], "last": JOBS.latest("review")}


# ---------------------------------------------------------------- the live bot as a subprocess

class Bot:
    def __init__(self):
        self.proc, self.started = None, None

    def pidfile(self):
        return path("logs", "bot.pid")

    def _pid(self):
        """Our child, or one started by an earlier dashboard run (pid file) that is still alive."""
        if self.proc is not None:
            return self.proc.pid if self.proc.poll() is None else None
        try:
            with open(self.pidfile()) as f:
                d = json.load(f)
            os.kill(d["pid"], 0)
            self.started = self.started or d["started"]
            return d["pid"]
        except (OSError, ValueError, KeyError):
            return None

    def status(self):
        pid = self._pid()
        rc = self.proc.poll() if self.proc is not None else None
        return {"running": pid is not None, "pid": pid, "started": self.started if pid else None,
                "uptime": time.time() - self.started if pid and self.started else None, "exit_code": rc}

    def start(self, cmd):
        if self._pid():
            return False
        os.makedirs(path("logs"), exist_ok=True)
        log = open(path("logs", "bot.log"), "ab")
        log.write(f"\n===== dashboard started the bot {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
        log.flush()
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        log.close()
        self.started = time.time()
        with open(self.pidfile(), "w") as f:
            json.dump({"pid": self.proc.pid, "started": self.started}, f)
        return True

    def stop(self, wait=10.0):
        pid = self._pid()
        if not pid:
            return False
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
        end = time.time() + wait
        while time.time() < end and self._alive(pid):
            time.sleep(0.2)
        if self._alive(pid):
            os.killpg(pid, signal.SIGKILL)
        if self.proc is not None:
            self.proc.wait(timeout=5)
        try:
            os.remove(self.pidfile())
        except OSError:
            pass
        self.proc = None
        return True

    def _alive(self, pid):
        if self.proc is not None and self.proc.pid == pid:
            return self.proc.poll() is None
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


BOT = Bot()


def tail(p, lines=200):
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 64000))
        return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])


# ---------------------------------------------------------------- overview checklist

def overview_payload():
    mt5 = mt5_status()
    models = [m for m in models_payload() if m["family"] == "xgb" and m["part"] == "model"]
    newest = max((m["mtime"] for m in models), default=None)
    runs = list_backtests()
    g = grok_payload()
    return {"mt5": mt5, "bot": BOT.status(), "newest_model": newest,
            "last_backtest": ({k: runs[0].get(k) for k in ("id", "created", "verdict", "level", "symbol", "csv")} if runs else None),
            "grok": bool(g["xai"] or g["webhook"]), "env": env_status()}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "TradebotDashboard"

    def log_message(self, fmt, *args):
        pass  # quiet; errors show in responses

    def _allowed_hosts(self):
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(clean(body), ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def _host_ok(self):
        if self.headers.get("Host", "") not in self._allowed_hosts():
            self._send(421, {"error": "bad host"})
            return False
        return True

    def do_GET(self):
        if not self._host_ok():
            return
        url, _, query = self.path.partition("?")
        q = dict(parse_qsl(query))
        try:
            if url in ("/", "/index.html"):
                return self._static("index.html")
            if url.startswith("/static/"):
                return self._static(url[len("/static/"):])
            if url in ("/docs/README.md",) or re.match(r"^/docs/docs/[A-Za-z0-9_]+\.md$", url):
                with open(path(url[len("/docs/"):]), "rb") as f:
                    return self._send(200, f.read(), "text/plain; charset=utf-8")
            routes = {
                "/api/overview": overview_payload,
                "/api/mt5": mt5_status,
                "/api/bot": lambda: {**BOT.status(), "log": tail(path("logs", "bot.log"), int(q.get("lines", 200)) if q.get("lines", "").isdigit() else 200)},
                "/api/trades": lambda: trades_payload(q.get("symbol", ""), q.get("direction", "")),
                "/api/backtests": lambda: {"runs": list_backtests(), "csvs": csv_files(), "job": JOBS.latest("backtest")},
                "/api/models": lambda: {"models": models_payload(), "csvs": csv_files(), "job": JOBS.latest("train")},
                "/api/grok": grok_payload,
                "/api/settings": settings_payload,
            }
            if url in routes:
                return self._send(200, routes[url]())
            m = re.match(r"^/api/jobs/([0-9a-f]+)$", url)
            if m:
                j = JOBS.get(m.group(1))
                return self._send(200 if j else 404, j or {"error": "no such job"})
            m = re.match(r"^/api/backtests/([0-9a-f]+)/equity$", url)
            if m and ID_RE.match(m.group(1)):
                return self._send(200, {"equity": backtest_equity(m.group(1))})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    def _static(self, name):
        full = os.path.realpath(os.path.join(STATIC, name))
        if not full.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(full):
            return self._send(404, {"error": "not found"})
        types = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}
        with open(full, "rb") as f:
            self._send(200, f.read(), types.get(os.path.splitext(full)[1], "application/octet-stream"))

    def do_POST(self):
        if not self._host_ok():
            return
        origin = self.headers.get("Origin", "")
        if origin not in {"http://" + h for h in self._allowed_hosts()}:
            return self._send(403, {"error": "cross-origin request refused"})
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._send(415, {"error": "JSON body required"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(min(length, 65536)) or b"null")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._send(400, {"error": "JSON object body required"})
        try:
            code, out = self._post(self.path, body)
            self._send(code, out)
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    def _post(self, url, body):
        if url == "/api/bot/start":
            if BOT.status()["running"]:
                return 409, {"error": "البوت شغال بالفعل"}
            acc = mt5_status()
            if not acc.get("connected"):
                return 409, {"error": "MT5 مش متوصل، شغّل ./run_bot_mac.sh --terminal-only الأول"}
            if acc["trade_mode"] == 2 and str(body.get("confirm", "")).strip() != str(acc["login"]):
                return 403, {"error": "ده حساب حقيقي: اكتب رقم الحساب بالظبط عشان تأكد", "need_confirm": True}
            BOT.start(BOT_CMD)
            return 200, BOT.status()
        if url == "/api/bot/stop":
            return 200, {"stopped": BOT.stop(), **BOT.status()}
        if url == "/api/backtests":
            csv, symbol = str(body.get("csv", "")), str(body.get("symbol", "")).upper()
            if csv not in csv_files() or not SYMBOL_RE.match(symbol):
                return 400, {"error": "اختار ملف CSV ورمز صحيح"}
            try:
                spread = float(body.get("spread"))
                assert 0 < spread < 1000
            except (TypeError, ValueError, AssertionError):
                return 400, {"error": "الـ spread لازم يبقى رقم موجب"}
            jid = uuid.uuid4().hex[:12]
            meta = {"csv": csv, "symbol": symbol, "spread": spread}
            cmd = [PY, "-u", "-m", "scripts.backtest", "--csv", csv, "--symbol", symbol, "--spread", repr(spread),
                   "--trades-out", os.path.join(backtests_dir(), jid + "_trades.csv")]
            return self._job("backtest", cmd, save_backtest, meta, jid)
        if url == "/api/train":
            csv, symbol = str(body.get("csv", "")), str(body.get("symbol", "")).upper()
            if csv not in csv_files() or not SYMBOL_RE.match(symbol):
                return 400, {"error": "اختار ملف CSV ورمز صحيح"}
            return self._job("train", [PY, "-u", "-m", "scripts.train_csv", "--csv", csv, "--symbol", symbol], None, {"csv": csv, "symbol": symbol})
        if url == "/api/review":
            days = body.get("days", 1)
            days = days if isinstance(days, int) and 1 <= days <= 90 else 1
            return self._job("review", [PY, "-u", "-m", "scripts.daily_review", "--no-telegram", "--days", str(days)], None, {"days": days})
        return 404, {"error": "not found"}

    def _job(self, kind, cmd, on_done, meta, jid=None):
        jid = JOBS.start(kind, cmd, on_done, meta, jid)
        if jid is None:
            return 409, {"error": "فيه شغلانة من النوع ده شغالة دلوقتي، استنى لما تخلص"}
        return 200, {"job": jid}


def make_server(port=8050):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
