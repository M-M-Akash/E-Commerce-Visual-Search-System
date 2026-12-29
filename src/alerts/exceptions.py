class SlackError(Exception):
    """The message was not delivered. Never contains the webhook URL, which is a secret."""
