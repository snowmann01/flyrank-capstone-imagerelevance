from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api import costs, health, images, jobs, posts, reviews
from app.config import get_settings


def create_app() -> FastAPI:
    """FastAPI application factory."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    app = FastAPI(
        title="AI Image Understanding & Content Matching Engine",
        description="FlyRank Backend Track Capstone — Vision AI + semantic matching with Mismatch Guard",
        version="1.0.0",
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": "Validation failed", "errors": exc.errors()},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    app.include_router(health.router)
    app.include_router(images.router)
    app.include_router(jobs.router)
    app.include_router(posts.router)
    app.include_router(reviews.router)
    app.include_router(costs.router)

    return app


app = create_app()
