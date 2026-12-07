"""
Grok (xAI API) as an advisor around the model, never as the model.

The XGBoost signal decides direction because only it can be backtested over a year of candles. Grok is used where
reading and judgement help and minutes of latency are fine:
- MarketGuard: before a new trade, "is this a sensible hour to open {symbol}?" given the economic calendar.
  It can only BLOCK a trade, never create one, and any error lets the trade through (same as the news filter).
- review(): turns the day's trade log numbers into a short written review.

Off unless XAI_API_KEY is set in .env and Config.AI_GUARD_ENABLED is True.

Without an xAI key, review() can go through a Cursor Automation running Grok instead (GROK_WEBHOOK_URL/TOKEN):
one POST starts a run, and the automation sends the review to Telegram itself (docs/GROK_CURSOR.md). That path
is minutes and one-way, so MarketGuard stays on the API only.
"""
import datetime
import json
import logging
import os
import time

import requests

from tradebot.config import Config

logger = logging.getLogger("Grok")
API_URL = "https://api.x.ai/v1/chat/completions"


def available() -> bool:
    return bool(os.getenv("XAI_API_KEY"))


def ask_json(system: str, user: str, timeout: float = 30.0) -> dict:
    """One chat call that must answer a JSON object. Raises on HTTP errors or a non-JSON answer."""
    res = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {os.getenv('XAI_API_KEY', '')}", "Content-Type": "application/json"},
        json={
            "model": os.getenv("XAI_MODEL", "grok-4"),
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=timeout,
    )
    res.raise_for_status()
    text = res.json()["choices"][0]["message"]["content"]
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


GUARD_SYSTEM = (
    "You are the risk desk for an automated intraday FX/CFD bot that holds trades for up to 4 hours. "
    "You do not predict direction. Decide only whether opening a NEW position in the next hour is sensible, "
    "given the scheduled events listed and the time. Answer JSON: "
    '{"risk": "normal" | "caution" | "avoid", "reason": "<one short sentence>"}. '
    'Use "avoid" only for a concrete reason: a high-impact release for one of the pair\'s currencies within the hour, '
    "a central-bank decision or speech in the window, or a market closed or about to close."
)


class MarketGuard:
    """Asks Grok at most once per symbol per Config.AI_GUARD_TTL_MIN; the answer is reused in between."""

    def __init__(self, ask=ask_json, clock=time.monotonic):
        self._ask, self._clock, self._cache = ask, clock, {}

    def check(self, symbol: str, now_utc: datetime.datetime, events: list) -> tuple:
        """Returns (blocked, reason)."""
        if not (Config.AI_GUARD_ENABLED and available()):
            return False, "AI guard off"
        hit = self._cache.get(symbol)
        if hit and self._clock() - hit[0] < Config.AI_GUARD_TTL_MIN * 60:
            verdict = hit[1]
        else:
            listed = "\n".join(f"- {e['time']} {e['currency']}: {e['event']} (in {e['minutes_until']} min)" for e in events) or "- none listed"
            try:
                verdict = self._ask(GUARD_SYSTEM, f"Symbol: {symbol}\nNow: {now_utc:%A %Y-%m-%d %H:%M} UTC\nScheduled high-impact events, next 4h:\n{listed}")
            except Exception as e:  # an advisor that is down must not stop trading
                logger.warning("[Grok] guard unavailable for %s: %s", symbol, e)
                return False, "AI guard unavailable"
            self._cache[symbol] = (self._clock(), verdict)
        risk = str(verdict.get("risk", "normal")).lower()
        reason = str(verdict.get("reason", ""))[:200]
        if risk == "avoid":
            return True, f"AI GUARD: {reason}"
        if risk == "caution":
            logger.info("[Grok] caution on %s: %s", symbol, reason)
        return False, f"AI guard {risk}"


REVIEW_SYSTEM = (
    "You review an automated trading bot's day for its owner. Write in Egyptian Arabic, plain and direct, "
    "at most 8 short lines. Use only the numbers given; never invent trades or prices. Say what lost money, "
    "any pattern you see (session, direction, exit reason), and one concrete thing to check next. "
    'Answer JSON: {"review": "<text>"}.'
)


def review(stats: dict) -> str:
    return str(ask_json(REVIEW_SYSTEM, json.dumps(stats, default=str), timeout=60).get("review", "")).strip()


def webhook_available() -> bool:
    return bool(os.getenv("GROK_WEBHOOK_URL") and os.getenv("GROK_WEBHOOK_TOKEN"))


def send_review_webhook(stats: dict) -> int:
    """Starts the trading review automation (docs/GROK_CURSOR.md). Returns the HTTP status; 200 means the run started."""
    res = requests.post(
        os.environ["GROK_WEBHOOK_URL"],
        headers={"Authorization": f"Bearer {os.environ['GROK_WEBHOOK_TOKEN']}", "Content-Type": "application/json"},
        json={"event": "trading_daily_review", "source": "tradebot", "instructions": REVIEW_SYSTEM, "stats": stats},
        timeout=15, allow_redirects=False,
    )
    return res.status_code
