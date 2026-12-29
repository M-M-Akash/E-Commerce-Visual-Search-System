import logging

import httpx
from pydantic import SecretStr

from src.alerts.exceptions import SlackError

# It logs the address of every request, and this one is a secret.
logging.getLogger("httpx").setLevel(logging.WARNING)

TIMEOUT_SECONDS = 10


async def send(webhook_url: SecretStr, text: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.post(webhook_url.get_secret_value(), json={"text": text})
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        # Only its type, because the message may contain the address.
        raise SlackError(f"Slack could not be reached ({type(exc).__name__})") from None
    if response.status_code != httpx.codes.OK:
        raise SlackError(f"Slack answered {response.status_code}: {response.text[:100]}")
