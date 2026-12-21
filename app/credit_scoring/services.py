"""Services for credit scoring feature.

This module contains the business logic for running the machine learning
pipeline (data cleaning, feature engineering, preprocessing, and single-pass
SHAP explainability) on incoming REST API loan applications.
"""

import logging
from typing import Any, Dict

import joblib
import pandas as pd

from app.credit_scoring.schemas import BorrowerProfile, RiskFactor
from ml.src.config import PipelineConfig
from ml.src.data_cleaner import DataCleaner
from ml.src.feature_engineer import FeatureEngineer
from ml.src.preprocessor import Preprocessor
from ml.src.shap_explainer import SHAPExplainer

logger = logging.getLogger(__name__)


class PredictorService:
    """Service for making credit risk predictions and generating explanations."""

    def __init__(
        self,
        model_path: str,
        preprocessor_path: str,
        explainer_path: str,
    ) -> None:
        """Initialize the PredictorService by loading serialized artifacts."""
        logger.info("Initializing PredictorService and loading ML artifacts...")
        self._config = PipelineConfig()

        try:
            self._preprocessor = Preprocessor.load(preprocessor_path, self._config)
            self._explainer = SHAPExplainer.load(explainer_path)
            self._model = joblib.load(model_path)
            logger.info("Successfully loaded all ML artifacts into memory.")
        except Exception as e:
            logger.error(
                "Failed to load ML artifacts: %s. PredictorService is degraded.", e
            )
            self._model = None
            self._preprocessor = None
            self._explainer = None

    def is_ready(self) -> bool:
        """Return True only when all ML artifacts are loaded."""
        return (
            self._model is not None
            and self._preprocessor is not None
            and self._explainer is not None
        )

    def predict_risk(self, profile: BorrowerProfile) -> Dict[str, Any]:
        """Run the applicant profile through the ML pipeline and SHAP explainer."""
        if not self.is_ready():
            raise RuntimeError(
                "PredictorService is unavailable due to artifact loading failure."
            )

        logger.info("Processing loan scoring request for applicant...")

        # 1. Convert profile to DataFrame (Pydantic v2 API)
        raw_dict = profile.model_dump()
        df = pd.DataFrame([raw_dict])

        # 2. Stateless cleaning (using a dummy target series of length 1)
        cleaner = DataCleaner(self._config)
        dummy_y = pd.Series([0])
        cleaned_df, _ = cleaner.clean(df, dummy_y)

        # 3. Engineer features
        engineer = FeatureEngineer(self._config)
        featured_df = engineer.engineer(cleaned_df)

        # 4. Transform features using fitted preprocessor
        processed_features = self._preprocessor.transform(featured_df)

        # 5. Predict default probability
        risk_score = float(self._model.predict_proba(processed_features)[:, 1][0])
        logger.info("Scored risk probability: %.4f", risk_score)

        # 6. Categorise risk and recommendation
        if risk_score < 0.30:
            category = "low_risk"
            recommendation = "approve"
        elif risk_score < 0.50:
            category = "medium_risk"
            recommendation = "approve"
        else:
            category = "high_risk"
            recommendation = "decline"

        # 7. Single-pass SHAP computation + thread-safe waterfall plot
        logger.info("Generating SHAP explanations and waterfall plot...")
        all_factors, top_factors, waterfall_b64 = self._explainer.explain_and_plot(
            featured_df, top_n=5
        )

        all_risk_factors = [
            RiskFactor(
                feature=factor["feature"],
                impact=factor["impact"],
                direction=factor["direction"],
            )
            for factor in all_factors
        ]
        risk_factors = [
            RiskFactor(
                feature=factor["feature"],
                impact=factor["impact"],
                direction=factor["direction"],
            )
            for factor in top_factors
        ]

        return {
            "risk_score": risk_score,
            "risk_category": category,
            "recommendation": recommendation,
            "risk_factors": risk_factors,
            "all_risk_factors": all_risk_factors,
            "shap_waterfall_plot": waterfall_b64,
        }
