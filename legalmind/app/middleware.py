import time

from fastapi import Request
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.exception(
                "Unhandled request error path={} method={} latency_ms={}",
                request.url.path,
                request.method,
                latency_ms,
            )
            raise

        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "request completed path={} method={} status={} latency_ms={}",
            request.url.path,
            request.method,
            response.status_code,
            latency_ms,
        )
        return response
