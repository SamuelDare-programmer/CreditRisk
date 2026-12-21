"""Integration tests for the credit risk scoring FastAPI backend.

Tests GET /api/v1/health, API key authentication, POST /api/v1/score with full
and minimal payloads, strict validation (HTTP 422), and audit log persistence.
"""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def _base_profile() -> dict:
    return {
        "birthdate": "1990-01-01",
        "bank_account_type": "savings",
        "bank_name_clients": "gt bank",
        "longitude_gps": 3.4,
        "latitude_gps": 6.5,
        "employment_status_clients": "permanent",
        "loanamount": 10000.0,
        "totaldue": 11500.0,
        "termdays": 30,
        "approveddate": "2023-01-01",
        "creationdate": "2023-01-01",
        "prev_loan_count": 2,
        "prev_total_borrowed": 20000.0,
        "prev_avg_loan_amount": 10000.0,
        "prev_max_loan_amount": 10000.0,
        "prev_avg_totaldue": 11500.0,
        "prev_avg_term_days": 30.0,
        "prev_late_repayment_count": 0,
        "prev_late_repayment_ratio": 0.0,
        "prev_repayment_speed_avg": 0.0,
    }


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict:
    return {"X-API-Key": settings.SECRET_KEY}


def test_health_endpoint(client: TestClient) -> None:
    """Health check returns HTTP 200 and healthy status after lifespan init."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_score_requires_valid_api_key(client: TestClient) -> None:
    """Missing or invalid X-API-Key header must return HTTP 403."""
    payload = _base_profile()

    res_missing = client.post("/api/v1/score", json=payload)
    assert res_missing.status_code == 403

    res_wrong = client.post(
        "/api/v1/score",
        json=payload,
        headers={"X-API-Key": "definitely-wrong-key"},
    )
    assert res_wrong.status_code == 403


def test_score_endpoint_omitted_optional_fields(
    client: TestClient, auth_headers: dict
) -> None:
    """Omitting all 6 optional Nigerian alternative-data fields must return 200."""
    response = client.post("/api/v1/score", json=_base_profile(), headers=auth_headers)
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["risk_score"], float)
    assert 0.0 <= data["risk_score"] <= 1.0
    assert data["risk_category"] in ["low_risk", "medium_risk", "high_risk"]
    assert data["recommendation"] in ["approve", "decline"]
    assert isinstance(data["risk_factors"], list)
    assert 1 <= len(data["risk_factors"]) <= 5
    assert data["shap_waterfall_plot"]

    factor = data["risk_factors"][0]
    assert set(factor.keys()) == {"feature", "impact", "direction"}
    assert factor["direction"] in ["increased_risk", "decreased_risk"]


def test_score_endpoint_full_payload_and_audit_log(
    client: TestClient, auth_headers: dict
) -> None:
    """Full payload succeeds and logs all SHAP factors vs top-5 summary."""
    payload = _base_profile()
    payload.update(
        {
            "has_bvn": True,
            "ussd_bank_usage": 12,
            "monthly_airtime_spend": 5000.0,
            "active_betting_account": False,
            "telco_provider": "MTN",
            "annual_income": 2000000.0,
        }
    )

    response = client.post("/api/v1/score", json=payload, headers=auth_headers)
    assert response.status_code == 200

    if settings.async_database_url.startswith("sqlite"):
        conn = sqlite3.connect("data/credit_risk.db")
        try:
            row = conn.execute(
                "SELECT shap_values, top_factors FROM scoring_logs "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
        assert row is not None
        all_shap = json.loads(row[0])
        top_shap = json.loads(row[1])
        assert len(top_shap) == 5
        assert len(all_shap) > len(top_shap)


def test_score_validation_rejects_bad_dates_and_business_rules(
    client: TestClient, auth_headers: dict
) -> None:
    """Non-ISO dates and cross-field rule violations must return HTTP 422."""
    bad_date = _base_profile()
    bad_date["birthdate"] = "15-04-1990"
    assert (
        client.post("/api/v1/score", json=bad_date, headers=auth_headers).status_code
        == 422
    )

    bad_due = _base_profile()
    bad_due["totaldue"] = 5000.0  # < loanamount (10000.0)
    assert (
        client.post("/api/v1/score", json=bad_due, headers=auth_headers).status_code
        == 422
    )

    bad_late = _base_profile()
    bad_late["prev_late_repayment_count"] = 5  # > prev_loan_count (2)
    assert (
        client.post("/api/v1/score", json=bad_late, headers=auth_headers).status_code
        == 422
    )

    # Exact 18th birthday must be accepted
    exact_18 = _base_profile()
    exact_18["birthdate"] = "2005-01-01"
    exact_18["approveddate"] = "2023-01-01"
    exact_18["creationdate"] = "2023-01-01"
    assert (
        client.post("/api/v1/score", json=exact_18, headers=auth_headers).status_code
        == 200
    )
