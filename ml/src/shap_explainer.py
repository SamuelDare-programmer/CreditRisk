"""SHAP explainability module for the credit risk ML pipeline.

Provides the SHAPExplainer class to generate per-applicant risk factors and
thread-safe waterfall plots in a single SHAP computation pass.
"""

import base64
import io
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from ml.src.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# shap.waterfall_plot uses global matplotlib.pyplot state internally.
_PLOT_LOCK = threading.Lock()


class SHAPExplainer:
    """Computes and formats feature-level SHAP explanations for credit decisions."""

    def __init__(
        self,
        model: Any,
        preprocessor: Preprocessor,
        background_data: np.ndarray,
    ) -> None:
        """Initialise the SHAPExplainer.

        Args:
            model: Trained classifier model.
            preprocessor: Fitted Preprocessor instance.
            background_data: Representative sample of unresampled transformed
                training features used as a reference distribution.
        """
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = preprocessor.get_feature_names()

        logger.info("Initializing SHAP Explainer...")

        model_name = type(model).__name__
        if "LogisticRegression" in model_name:
            logger.info(
                "Detected Linear Model. Using shap.LinearExplainer with background."
            )
            self.explainer = shap.LinearExplainer(
                model,
                background_data,
                feature_names=self.feature_names,
            )
        else:
            logger.info("Detected Tree Ensemble. Using shap.Explainer.")
            self.explainer = shap.Explainer(
                model,
                feature_names=self.feature_names,
            )

    def _compute_shap_values(self, input_df: pd.DataFrame):
        if len(input_df) != 1:
            raise ValueError(
                "SHAP Explainer expects exactly one row for real-time explanations."
            )
        X_transformed = self.preprocessor.transform(input_df)
        return self.explainer(X_transformed)

    def _extract_factors(self, shap_values: Any) -> List[Dict[str, Any]]:
        if hasattr(shap_values, "values"):
            values = shap_values.values[0]
        else:
            values = shap_values[0]

        if len(values.shape) > 1 and values.shape[-1] == 2:
            values = values[:, 1]
        elif len(values.shape) > 1:
            values = values[0]

        explanations: List[Dict[str, Any]] = []
        for feat_name, val in zip(self.feature_names, values):
            clean_name = feat_name.split("__")[-1]
            direction = "increased_risk" if val > 0 else "decreased_risk"
            explanations.append(
                {
                    "feature": clean_name,
                    "impact": float(abs(val)),
                    "direction": direction,
                }
            )

        explanations.sort(key=lambda x: x["impact"], reverse=True)
        return explanations

    @staticmethod
    def _render_waterfall_plot(shap_values: Any) -> str:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if hasattr(shap_values, "values") and len(shap_values.values.shape) > 2:
            explanation = shap_values[0, :, 1]
        else:
            explanation = shap_values[0]

        with _PLOT_LOCK:
            fig = plt.figure(figsize=(10, 6))
            try:
                shap.waterfall_plot(explanation, max_display=10, show=False)
                plt.title(
                    "SHAP Waterfall — Feature Contributions to Default Risk",
                    fontsize=12,
                )
                plt.tight_layout()

                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                buf.seek(0)
                encoded = base64.b64encode(buf.read()).decode("utf-8")
            finally:
                plt.close(fig)

        logger.info("Generated SHAP waterfall plot (%d bytes encoded)", len(encoded))
        return encoded

    def explain_and_plot(
        self, input_df: pd.DataFrame, top_n: int = 5
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
        """Compute SHAP values once, returning all factors, top factors, and plot."""
        shap_values = self._compute_shap_values(input_df)
        all_factors = self._extract_factors(shap_values)
        top_factors = all_factors[:top_n]

        try:
            waterfall_b64: Optional[str] = self._render_waterfall_plot(shap_values)
        except Exception as e:
            logger.warning("Failed to generate waterfall plot: %s", e)
            waterfall_b64 = None

        return all_factors, top_factors, waterfall_b64

    def explain(self, input_df: pd.DataFrame, top_n: int = 5) -> List[Dict[str, Any]]:
        """Generate ranked SHAP explanations for a single applicant."""
        shap_values = self._compute_shap_values(input_df)
        return self._extract_factors(shap_values)[:top_n]

    def generate_waterfall_plot(self, input_df: pd.DataFrame) -> str:
        """Generate a SHAP waterfall plot as a base64-encoded PNG string."""
        shap_values = self._compute_shap_values(input_df)
        return self._render_waterfall_plot(shap_values)

    def save(self, path: str) -> None:
        """Serialise the SHAPExplainer instance to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        logger.info("SHAPExplainer saved successfully to %s", path)

    @classmethod
    def load(cls, path: str) -> "SHAPExplainer":
        """Load a serialised SHAPExplainer instance from disk."""
        instance = joblib.load(path)
        logger.info("SHAPExplainer loaded successfully from %s", path)
        return instance
