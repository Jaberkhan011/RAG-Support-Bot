"""Optional API authentication for deployments that expose HTTP endpoints."""

from fastapi import Header, HTTPException, status

import company_supportbot.config as config


def require_api_access(authorization: str | None = Header(default=None)) -> None:
    if not config.API_AUTH_TOKEN:
        return
    if authorization != f"Bearer {config.API_AUTH_TOKEN}":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_admin_access(authorization: str | None = Header(default=None)) -> None:
    require_api_access(authorization)
