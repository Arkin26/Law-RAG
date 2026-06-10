from collections.abc import AsyncGenerator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

ASYNCPG_INCOMPATIBLE_QUERY_PARAMS = frozenset(
    {
        "sslmode",
        "channel_binding",
        "options",
        "sslcert",
        "sslkey",
        "sslrootcert",
        "sslcrl",
    }
)

_SSL_REQUIRED_MODES = frozenset({"require", "verify-ca", "verify-full", "prefer"})


def _convert_scheme(url: str) -> str:
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://") :]
    return url


def _prepare_database_url(url: str) -> tuple[str, dict]:
    """Normalize scheme and strip libpq query params that asyncpg rejects."""
    converted = _convert_scheme(url)
    parsed = urlparse(converted)
    connect_args: dict = {}
    filtered_query: list[tuple[str, str]] = []

    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        lowered = key.lower()
        if lowered == "sslmode":
            if value in _SSL_REQUIRED_MODES:
                connect_args["ssl"] = True
            continue
        if lowered in ASYNCPG_INCOMPATIBLE_QUERY_PARAMS:
            continue
        filtered_query.append((key, value))

    normalized = urlunparse(parsed._replace(query=urlencode(filtered_query)))
    return normalized, connect_args


def normalize_database_url(url: str) -> str:
    normalized, _ = _prepare_database_url(url)
    return normalized


def database_connect_args(url: str) -> dict:
    _, connect_args = _prepare_database_url(url)
    return connect_args


settings = get_settings()
_is_production = settings.environment == "production"
_database_url = normalize_database_url(settings.database_url)
_connect_args = database_connect_args(settings.database_url)

engine = create_async_engine(
    _database_url,
    connect_args=_connect_args,
    echo=False,
    pool_pre_ping=True,
    pool_size=3 if _is_production else 10,
    max_overflow=5 if _is_production else 20,
)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
