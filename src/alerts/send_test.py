"""Check that alerts reach your Slack channel:

uv run python -m src.alerts.send_test
"""

import asyncio
import sys

from src.alerts import slack
from src.alerts.config import alerts_settings
from src.alerts.exceptions import SlackError


async def main() -> None:
    if alerts_settings.SLACK_WEBHOOK_URL is None:
        sys.exit("ALERTS_SLACK_WEBHOOK_URL is blank in .env, so alerts only go to the log.")
    try:
        await slack.send(alerts_settings.SLACK_WEBHOOK_URL, "Test: visual search alerts work.")
    except SlackError as exc:
        sys.exit(f"{exc}. Check ALERTS_SLACK_WEBHOOK_URL in .env.")
    print("Sent. Restart the worker if you changed .env, so that it uses the same address.")


if __name__ == "__main__":
    asyncio.run(main())
