from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL or SQLite."""
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )


_engine = create_db_engine(get_settings().database_url)
SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, class_=Session)


def get_engine() -> Engine:
    """Return the active SQLAlchemy engine."""
    return _engine


def configure_database(database_url: str) -> None:
    """Rebind global engine and sessionmaker (used in tests or CLI scripts)."""
    global _engine, SessionLocal
    _engine = create_db_engine(database_url)
    SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, class_=Session)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
