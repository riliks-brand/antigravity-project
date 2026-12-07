# Grok through a Cursor Automation (no xAI key)

The bot's Grok features normally use the xAI API (`XAI_API_KEY`). Without a key, the **daily review** can go through
a Cursor Automation that runs on Grok, the way the Tarqumi CRM's "Grok Bot" does:

`python -m scripts.daily_review` → one POST to the automation → the automation writes the review → it sends it to Telegram.

The **pre-trade risk check (MarketGuard) stays off** on this path. It needs an answer in seconds, before the trade.
An automation answers minutes later, and only to a public URL, which the bot on a laptop does not have.

## Make a separate automation (not the CRM's)

The CRM's automation is the sales agent: it answers on the CRM's `reply_url` and updates the leads dashboard.
Trading numbers sent there would land in the sales chat. In Cursor, create a new Automation:

- Trigger: Webhook. Copy its URL and token.
- Model: Grok.
- Secrets: `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (the same values as the bot's .env).
- Instructions:

```text
You get a POST with JSON: {"event": "trading_daily_review", "instructions": "...", "stats": {...}}.
Follow "instructions" to write the review from "stats" (Egyptian Arabic, at most 8 short lines, only the numbers given).
Then send it to Telegram:
  POST https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage
  {"chat_id": "$TELEGRAM_CHAT_ID", "text": "📊 مراجعة اليوم\n<the review>"}
Do nothing else: no files, no commits, no other requests.
```

Then in the bot's `.env`:

```
GROK_WEBHOOK_URL=<the new automation's URL>
GROK_WEBHOOK_TOKEN=<its token>
```

`python -m scripts.daily_review --days 7` prints "Grok automation started" when Cursor accepted the run.
