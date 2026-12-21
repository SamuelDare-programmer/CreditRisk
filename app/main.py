"""Main FastAPI application entry point.

This module initializes the FastAPI application, includes routers,
configures middleware, CORS, ML artifact loading, and database lifecycle.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import init_db, settings
from app.core.middleware import LoggingMiddleware
from app.credit_scoring.routes import router as credit_scoring_router
from app.credit_scoring.services import PredictorService

# Register SQLAlchemy models before create_all without shadowing `app`
from app.models.sqlalchemy import ScoringLog  # noqa: F401

logger = logging.getLogger(__name__)

_DEFAULT_SECRET_KEY = "dev-secret-key-change-in-prod"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler.

    Initialises the database tables and loads ML artifacts into app.state.
    """
    if settings.SECRET_KEY == _DEFAULT_SECRET_KEY:
        logger.warning(
            "Using default SECRET_KEY; set a strong SECRET_KEY in production!"
        )

    logger.info("Starting up — initialising database...")
    await init_db()
    logger.info("Database initialised successfully.")

    app.state.predictor_service = PredictorService(
        model_path=settings.MODEL_PATH,
        preprocessor_path=settings.PREPROCESSOR_PATH,
        explainer_path=settings.EXPLAINER_PATH,
    )
    yield
    logger.info("Shutting down...")


def create_application() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=settings.DESCRIPTION,
        lifespan=lifespan,
    )

    # --- Middleware ---
    application.add_middleware(LoggingMiddleware)
    allow_credentials = "*" not in settings.CORS_ORIGINS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

    # --- Routers ---
    application.include_router(credit_scoring_router, prefix=settings.API_V1_STR)

    return application


app = create_application()
