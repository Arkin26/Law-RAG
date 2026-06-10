from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


def normalize_database_url(url: str) -> str:
    """Railway provides postgresql:// but we use asyncpg, not psycopg2."""
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://") :]
    return url


settings = get_settings()
_is_production = settings.environment == "production"

engine = create_async_engine(
    normalize_database_url(settings.database_url),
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
