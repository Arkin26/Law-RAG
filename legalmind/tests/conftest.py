import asyncio
import uuid

import pytest
from httpx import AsyncClient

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


async def create_test_case(
    client: AsyncClient,
    name: str | None = None,
    case_type: str = "NDA",
    tenant_id: str = "default",
) -> str:
    response = await client.post(
        "/cases",
        json={
            "name": name or f"Test Case {uuid.uuid4().hex[:8]}",
            "case_type": case_type,
            "tenant_id": tenant_id,
        },
    )
    assert response.status_code == 201
    return response.json()["id"]
