#!/bin/bash
# Opens the bot's dashboard in the browser: http://127.0.0.1:8050 (Ctrl+C here stops the dashboard)
cd "$(dirname "$0")"
(sleep 2; open http://127.0.0.1:8050) &
exec .venv/bin/python -m scripts.dashboard
