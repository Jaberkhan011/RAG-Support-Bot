"""Create database connections only when a database operation is requested."""

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


def database_url() -> str:
    value = os.getenv("DATABASE_URL", "").strip()
    if not value:
        raise RuntimeError(
            "DATABASE_URL is required for PostgreSQL operations. "
            "Set it to a URL such as "
            "postgresql+psycopg://supportbot:password@127.0.0.1:5432/supportbot."
        )
    return value


def create_database_engine() -> Engine:
    return create_engine(database_url(), pool_pre_ping=True)
