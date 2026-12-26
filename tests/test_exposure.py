"""Which endpoints exist, checked in a fresh process because routes are fixed at import."""

import json
import os
import subprocess
import sys

import pytest

PROBE = """
import json
from starlette.testclient import TestClient
from src.main import app
# Not used as a context manager, so startup (models, databases) doesn't run.
ui = TestClient(app).get("/ui/").status_code
print(json.dumps({"paths": list(app.openapi()["paths"]), "ui": ui}))
"""


@pytest.mark.parametrize("enabled", [False, True])
def test_gallery_and_ui_are_only_served_when_enabled(enabled: bool) -> None:
    env = os.environ | {"ENVIRONMENT": "local", "GALLERY_API_ENABLED": str(enabled)}
    result = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True
    )
    served = json.loads(result.stdout.splitlines()[-1])
    assert "/search/stream" in served["paths"]
    assert any(p.startswith("/gallery") for p in served["paths"]) is enabled
    assert served["ui"] == (200 if enabled else 404)
