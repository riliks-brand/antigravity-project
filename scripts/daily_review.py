"""
The day's closed trades, summed up here and written up by Grok, printed and sent on Telegram.

    python -m scripts.daily_review              # today (UTC)
    python -m scripts.daily_review --days 7     # last week

The numbers are computed here from trading_history.csv; Grok only words them (it is told not to invent any).
"""
import argparse
import datetime

import pandas as pd

from tradebot.ai import grok
from tradebot.config import Config


def day_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    won = trades["pnl"] > 0
    by = lambda col: trades.groupby(col)["pnl"].agg(trades="count", pnl="sum", win_rate=lambda s: round(float((s > 0).mean()), 2)).round(2).to_dict("index")
    return {
        "trades": len(trades),
        "win_rate": round(float(won.mean()), 2),
        "pnl_total": round(float(trades["pnl"].sum()), 2),
        "avg_win": round(float(trades.loc[won, "pnl"].mean()), 2) if won.any() else 0.0,
        "avg_loss": round(float(trades.loc[~won, "pnl"].mean()), 2) if (~won).any() else 0.0,
        "by_symbol": by("symbol"), "by_direction": by("direction"),
        "by_session": by("session") if "session" in trades else {},
        "by_close_reason": by("close_reason") if "close_reason" in trades else {},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--no-telegram", action="store_true")
    a = p.parse_args(argv)

    df = pd.read_csv(Config.TRADING_HISTORY_FILE, parse_dates=["close_time"])
    since = datetime.datetime.utcnow() - datetime.timedelta(days=a.days)
    stats = {"period_days": a.days, **day_stats(df[df["close_time"] >= since])}

    if not stats["trades"]:
        text = f"مفيش صفقات اتقفلت في آخر {a.days} يوم."
    elif grok.available():
        text = grok.review(stats)
    elif grok.webhook_available():  # the Cursor automation writes and sends the review itself
        status = grok.send_review_webhook(stats)
        print("Grok automation started, the review arrives on Telegram" if status == 200 else f"Grok automation answered {status}")
        return
    else:
        text = f"{stats['trades']} صفقة · نسبة الكسب {stats['win_rate']:.0%} · الإجمالي {stats['pnl_total']} (حط XAI_API_KEY أو GROK_WEBHOOK_URL/TOKEN في .env عشان Grok يكتب المراجعة)"
    print(text)
    if not a.no_telegram:
        from tradebot.execution.notifier import get_notifier
        get_notifier().send(f"📊 مراجعة اليوم\n{text}", level="DAILY", force=True)


if __name__ == "__main__":
    main()
