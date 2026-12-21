"""Core configuration for the application.

This module defines application settings using Pydantic BaseSettings
for environment variable management and validation.
"""

import os
from typing import Any, AsyncGenerator, Dict, List, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase


def _parse_async_database_url(raw_url: str) -> Tuple[str, Dict[str, Any]]:
    """Normalize PostgreSQL URLs for asyncpg and extract SSL connect args."""
    url = raw_url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    connect_args: Dict[str, Any] = {}
    if url.startswith("postgresql+asyncpg://"):
        parts = urlsplit(url)
        query_params = dict(parse_qsl(parts.query, keep_blank_values=True))
        sslmode = query_params.pop("sslmode", None)
        if sslmode in {"require", "verify-ca", "verify-full"}:
            connect_args["ssl"] = True
        url = urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                parts.path,
                urlencode(query_params),
                parts.fragment,
            )
        )

    return url, connect_args


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env")

    PROJECT_NAME: str = "Credit Risk Scoring System"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = (
        "RESTful API for credit risk scoring with interactive SHAP explanations"
    )
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = "dev-secret-key-change-in-prod"
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/credit_risk.db"
    DEBUG: bool = False
    CORS_ORIGINS: List[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    # --- ML Artifact Paths ---
    MODEL_PATH: str = "ml/artefacts/model.pkl"
    PREPROCESSOR_PATH: str = "ml/artefacts/preprocessor.pkl"
    EXPLAINER_PATH: str = "ml/artefacts/explainer.pkl"

    @property
    def async_database_url(self) -> str:
        """Return async SQLAlchemy-compatible database URL."""
        url, _ = _parse_async_database_url(self.DATABASE_URL)
        return url

    @property
    def async_engine_connect_args(self) -> Dict[str, Any]:
        """Return driver-specific async engine connection kwargs."""
        _, connect_args = _parse_async_database_url(self.DATABASE_URL)
        return connect_args


settings = Settings()


# --- SQLAlchemy Async Setup ---


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all ORM models."""

    pass


if settings.async_database_url.startswith("sqlite"):
    os.makedirs("data", exist_ok=True)

engine = create_async_engine(
    settings.async_database_url,
    echo=False,
    connect_args=settings.async_engine_connect_args,
)
async_session_factory = async_sessionmaker(engine, expire_on_commit=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Provide an async database session via dependency injection."""
    async with async_session_factory() as session:
        yield session


async def init_db() -> None:
    """Create all database tables on application startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
