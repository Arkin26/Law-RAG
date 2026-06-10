import os
import subprocess
import uuid
from io import StringIO
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from loguru import logger

from app.config import get_settings
from app.main import app, lifespan
from tests.conftest import create_test_case
from app.services.vector_store import count_document_points

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF_DIR = PROJECT_ROOT / "storage" / "pdfs" / "sample_docs"
DOCKER_IMAGE = "legalmind-test"
RUN_DOCKER_TESTS = os.getenv("RUN_DOCKER_TESTS", "").lower() in {"1", "true", "yes"}


@pytest.fixture
async def http_client():
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.mark.skipif(
    not RUN_DOCKER_TESTS,
    reason="Set RUN_DOCKER_TESTS=1 to run Docker build tests (slow, ~20-30 min first build)",
)
@pytest.mark.skipif(
    subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not available",
)
def test_1_docker_image_builds_without_errors():
    """Docker image builds successfully and stays under 3GB."""
    result = subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stderr

    size_result = subprocess.run(
        ["docker", "image", "inspect", DOCKER_IMAGE, "--format", "{{.Size}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    image_size_bytes = int(size_result.stdout.strip())
    assert image_size_bytes < 3 * 1024 * 1024 * 1024


@pytest.mark.skipif(
    not RUN_DOCKER_TESTS,
    reason="Set RUN_DOCKER_TESTS=1 to run Docker container tests",
)
@pytest.mark.skipif(
    subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not available",
)
def test_2_docker_container_starts_and_health_ok():
    """Container starts and /health returns ok."""
    settings = get_settings()
    container_name = f"legalmind-test-{uuid.uuid4().hex[:8]}"

    subprocess.run(
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        timeout=1800,
    )

    subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)

    host_port = "8010"
    run_result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"{host_port}:8000",
            "--env",
            f"DATABASE_URL={settings.database_url}",
            "--env",
            f"QDRANT_URL={settings.qdrant_url}",
            "--env",
            "GROQ_API_KEY=your_groq_key_here",
            "--env",
            "ENVIRONMENT=development",
            DOCKER_IMAGE,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run_result.returncode == 0, run_result.stderr

    try:
        for _ in range(60):
            try:
                response = httpx.get(f"http://127.0.0.1:{host_port}/health", timeout=2.0)
                if response.status_code == 200 and response.json().get("status") == "ok":
                    break
            except httpx.RequestError:
                pass
            import time

            time.sleep(2)
        else:
            logs = subprocess.run(
                ["docker", "logs", container_name],
                capture_output=True,
                text=True,
            )
            raise AssertionError(f"Container health check failed.\n{logs.stdout}\n{logs.stderr}")
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)


@pytest.mark.asyncio
async def test_3_error_handling_returns_correct_status_codes(http_client: AsyncClient):
    """Validation and not-found errors return expected status codes."""
    upload_response = await http_client.post("/documents/upload")
    assert upload_response.status_code == 422

    missing_id = uuid.uuid4()
    get_response = await http_client.get(f"/documents/{missing_id}")
    assert get_response.status_code == 404

    query_response = await http_client.post("/query", json={"question": ""})
    assert query_response.status_code == 422

    for response in (upload_response, get_response, query_response):
        assert response.status_code != 500


@pytest.mark.asyncio
async def test_4_logs_are_structured_correctly(http_client: AsyncClient):
    """Request logging includes path and latency without exposing tracebacks."""
    log_buffer = StringIO()
    sink_id = logger.add(log_buffer, level="INFO")

    try:
        response = await http_client.get("/health")
        assert response.status_code == 200
    finally:
        logger.remove(sink_id)

    combined_output = log_buffer.getvalue()
    assert "/health" in combined_output
    assert "request completed" in combined_output
    assert "Traceback" not in response.text


@pytest.mark.asyncio
async def test_5_full_end_to_end_smoke_test(http_client: AsyncClient):
    """Upload, query, metrics, and delete flow works end-to-end."""
    case_id = await create_test_case(http_client, name="E2E Smoke Test Case")
    sample_pdf = sorted(SAMPLE_PDF_DIR.glob("*.pdf"), key=lambda p: p.stat().st_size)[0]
    with sample_pdf.open("rb") as pdf_file:
        upload_response = await http_client.post(
            "/documents/upload",
            data={"case_id": case_id},
            files={"file": (sample_pdf.name, pdf_file, "application/pdf")},
        )
    assert upload_response.status_code == 200
    document_id = upload_response.json()["document_id"]

    for _ in range(10):
        list_response = await http_client.get("/documents")
        document = next(
            (doc for doc in list_response.json()["documents"] if doc["id"] == document_id),
            None,
        )
        if document and document["status"] == "ready":
            break
        import asyncio

        await asyncio.sleep(0.2)
    else:
        pytest.fail("Uploaded document did not reach ready status")

    query_response = await http_client.post(
        "/query",
        json={"question": "What are the termination clauses?", "case_id": case_id},
    )
    assert query_response.status_code == 200
    query_data = query_response.json()
    assert query_data["answer"]
    assert query_data["citations"]

    metrics_before_delete = await http_client.get("/metrics")
    assert metrics_before_delete.status_code == 200
    assert metrics_before_delete.json()["total_queries"] >= 1

    delete_response = await http_client.delete(f"/documents/{document_id}")
    assert delete_response.status_code == 200

    list_after_delete = await http_client.get("/documents")
    remaining_ids = [doc["id"] for doc in list_after_delete.json()["documents"]]
    assert document_id not in remaining_ids
    assert count_document_points(uuid.UUID(document_id)) == 0
