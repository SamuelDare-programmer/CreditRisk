"""Routes for credit scoring feature.

Defines HTTP routes for health checks and borrower loan risk scoring.
All scoring requests are logged to the audit database with full SHAP values
and top-5 summary factors.
"""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import verify_api_key
from app.core.config import get_db, settings
from app.core.errors import ModelNotFoundError
from app.credit_scoring.schemas import (
    BorrowerProfile,
    HealthResponse,
    RiskScoreResponse,
)
from app.credit_scoring.services import PredictorService
from app.models.sqlalchemy.scoring_log import ScoringLog

logger = logging.getLogger(__name__)

router = APIRouter()


def get_predictor_service(request: Request) -> PredictorService:
    """Retrieve the PredictorService singleton stored on application state."""
    return request.app.state.predictor_service


@router.get("/health", response_model=HealthResponse)
async def health_check(
    predictor_service: PredictorService = Depends(get_predictor_service),
) -> HealthResponse:
    """Health check endpoint to verify service readiness."""
    if predictor_service is None or not predictor_service.is_ready():
        return HealthResponse(status="degraded")
    return HealthResponse(status="healthy")


@router.post("/score", response_model=RiskScoreResponse)
async def calculate_credit_score(
    profile: BorrowerProfile,
    api_key: str = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    predictor_service: PredictorService = Depends(get_predictor_service),
) -> RiskScoreResponse:
    """Calculate credit risk score and generate explanations for a borrower."""
    try:
        result = await run_in_threadpool(predictor_service.predict_risk, profile)
        all_risk_factors = result.pop("all_risk_factors", result["risk_factors"])
        response = RiskScoreResponse(**result)

        # --- Audit logging to database ---
        try:
            log_entry = ScoringLog(
                application_data=profile.model_dump_json(),
                risk_score=response.risk_score,
                default_probability=response.risk_score,
                risk_category=response.risk_category,
                recommendation=response.recommendation,
                shap_values=json.dumps(
                    [rf.model_dump() for rf in all_risk_factors]
                ),
                top_factors=json.dumps(
                    [rf.model_dump() for rf in response.risk_factors[:5]]
                ),
            )
            db.add(log_entry)
            await db.commit()
            logger.info("Scoring request logged to audit database.")
        except Exception as db_err:
            await db.rollback()
            logger.error("Failed to log scoring request to database: %s", db_err)

        return response

    except RuntimeError as e:
        logger.error("PredictorService runtime error: %s", e)
        raise ModelNotFoundError()
    except Exception as e:
        logger.exception("Failed to process credit scoring request: %s", e)
        detail = (
            f"Internal error processing request: {e}"
            if settings.DEBUG
            else "Internal server error"
        )
        raise HTTPException(status_code=500, detail=detail)
