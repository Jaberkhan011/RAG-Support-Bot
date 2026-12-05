from fastapi import HTTPException

import company_supportbot.config as config
from company_supportbot.api.auth import require_api_access


def test_auth_disabled_in_local_mode(monkeypatch):
    monkeypatch.setattr(config, "API_AUTH_TOKEN", "")
    require_api_access(None)


def test_auth_requires_bearer_token(monkeypatch):
    monkeypatch.setattr(config, "API_AUTH_TOKEN", "test-secret")

    try:
        require_api_access(None)
    except HTTPException as exc:
        assert exc.status_code == 401
    else:
        raise AssertionError("Expected authentication failure")


def test_auth_accepts_matching_bearer_token(monkeypatch):
    monkeypatch.setattr(config, "API_AUTH_TOKEN", "test-secret")
    require_api_access("Bearer test-secret")
