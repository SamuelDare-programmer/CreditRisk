"""SQLAlchemy ORM model for the scoring audit log.

Records every scoring request and its outcome to the database
for audit trail compliance and operational monitoring.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.core.config import Base


class ScoringLog(Base):
    """Audit log entry for a single credit scoring request."""

    __tablename__ = "scoring_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    application_data = Column(Text, nullable=False)
    risk_score = Column(Float, nullable=False)
    default_probability = Column(Float, nullable=False)
    risk_category = Column(String(20), nullable=False)
    recommendation = Column(String(10), nullable=False)
    shap_values = Column(Text, nullable=False)
    top_factors = Column(Text, nullable=False)
