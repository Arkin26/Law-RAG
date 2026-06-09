import asyncio

import pytest

from app.database import engine


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
async def dispose_db_engine():
    yield
    await engine.dispose()
