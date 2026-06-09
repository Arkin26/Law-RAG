import os
import subprocess
import sys
from pathlib import Path

import asyncpg
import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient

from app.config import get_settings
from app.main import app, lifespan

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
REQUIRED_ENV_KEYS = {
    "GROQ_API_KEY",
    "DATABASE_URL",
    "QDRANT_URL",
    "QDRANT_COLLECTION",
    "STORAGE_PATH",
    "JWT_SECRET",
    "ENVIRONMENT",
}


@pytest.fixture
async def http_client():
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.mark.asyncio
async def test_1_docker_compose_services_reachable():
    """Qdrant and PostgreSQL are reachable."""
    settings = get_settings()

    async with httpx.AsyncClient() as http_client:
        qdrant_response = await http_client.get(
            f"{settings.qdrant_url}/healthz",
            timeout=10.0,
        )
    assert qdrant_response.status_code == 200

    database_url = settings.database_url.replace(
        "postgresql+asyncpg://", "postgresql://"
    )
    conn = await asyncpg.connect(database_url)
    try:
        result = await conn.fetchval("SELECT 1")
        assert result == 1
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_2_fastapi_app_starts_without_errors():
    """FastAPI app imports and uvicorn can start on port 8000."""
    import app.main  # noqa: F401

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ},
    )
    try:
        for _ in range(30):
            try:
                async with httpx.AsyncClient() as http_client:
                    response = await http_client.get(
                        "http://127.0.0.1:8000/health",
                        timeout=2.0,
                    )
                if response.status_code == 200:
                    break
            except httpx.RequestError:
                import asyncio

                await asyncio.sleep(0.5)
        else:
            stdout, stderr = proc.communicate(timeout=5)
            raise AssertionError(
                f"uvicorn failed to start.\nstdout: {stdout.decode()}\nstderr: {stderr.decode()}"
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.asyncio
async def test_3_health_endpoint_returns_200(http_client: AsyncClient):
    """GET /health returns 200 with expected fields."""
    response = await http_client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["postgres"] == "connected"
    assert data["qdrant"] == "connected"


@pytest.mark.asyncio
async def test_4_qdrant_collection_exists(http_client: AsyncClient):
    """Collection legalmind_docs exists after startup."""
    await http_client.get("/health")

    settings = get_settings()
    qdrant = QdrantClient(url=settings.qdrant_url)
    collections = qdrant.get_collections().collections
    collection_names = {collection.name for collection in collections}
    assert settings.qdrant_collection in collection_names


def test_5_env_example_has_all_required_keys():
    """All 7 required keys are present in .env.example."""
    content = ENV_EXAMPLE_PATH.read_text()
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    keys = {line.split("=", 1)[0] for line in lines}
    assert REQUIRED_ENV_KEYS.issubset(keys)
