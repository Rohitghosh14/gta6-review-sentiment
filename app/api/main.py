"""FastAPI application entrypoint for the Review Reader backend adapter."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.models import EmptyAfterCleaningError, ModelRegistry, ModelUnavailableError
from app.api.schemas import HealthResponse, ModelsResponse, PredictRequest, PredictResponse

MAX_BODY_BYTES = 32 * 1024  # 32 KB request cap for 5,000-char JSON payloads


class _BodyTooLargeError(Exception):
    pass


class MaxBodySizeMiddleware:
    """Pure ASGI middleware enforcing a strict request payload size limit."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds the 32 KB limit."},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await resp(scope, receive, send)
                return

        total = 0

        async def limited_receive() -> Message:
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > self.max_bytes:
                    raise _BodyTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLargeError:
            resp = JSONResponse(
                status_code=413,
                content={"detail": "Request payload exceeds the 32 KB limit."},
            )
            await resp(scope, receive, send)


class SlidingWindowLimiter:
    """Thread-safe in-memory per-IP rate limiter for POST /predict."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True


def _allowed_origins() -> list[str]:
    origins = ["http://localhost:5173"]
    extra = os.getenv("ALLOWED_ORIGIN", "").strip()
    if extra and extra not in origins:
        origins.append(extra)
    return origins


def create_app(
    registry: ModelRegistry | None = None,
    rate_limit_per_min: int | None = None,
    preload_tfidf: bool = True,
) -> FastAPI:
    model_registry = registry if registry is not None else ModelRegistry()
    default_rate = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))
    limiter = SlidingWindowLimiter(
        max_requests=default_rate if rate_limit_per_min is None else rate_limit_per_min
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_tfidf and model_registry.is_available("tfidf"):
            try:
                model_registry._get_tfidf()
            except Exception:
                # Keep startup resilient if an environment fails to unpickle; /predict returns clean error.
                pass
        yield

    app = FastAPI(
        title="GTA VI Review Reader API",
        version="0.1.0",
        description="Thin inference adapter over saved gta_review_intelligence models.",
        lifespan=lifespan,
    )

    app.state.registry = model_registry
    app.state.limiter = limiter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_BODY_BYTES)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        models_map = model_registry.health_map()
        status = "ok" if all(state != "missing" for state in models_map.values()) else "degraded"
        return HealthResponse(status=status, models=models_map)

    @app.get("/models", response_model=ModelsResponse)
    def models() -> ModelsResponse:
        return ModelsResponse(models=model_registry.list_models())

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        client_ip = request.client.host if request.client else "local"
        if not limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )

        try:
            return model_registry.predict(
                text=payload.text,
                platform=payload.platform,
                model_id=payload.model,
            )
        except EmptyAfterCleaningError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
