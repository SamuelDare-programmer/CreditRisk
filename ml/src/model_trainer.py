"""Model training and evaluation module for the credit risk ML pipeline.

Trains four classifiers (Logistic Regression, Random Forest, XGBoost,
LightGBM), evaluates them with leak-free stratified cross-validation and a
held-out test set, and selects the best performer by CV score.
"""

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ml.src.config import PipelineConfig

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trains, cross-validates, evaluates, and persists credit risk models.

    Four classifiers are initialised with reproducible hyper-parameters and
    benchmarked on the same stratified splits. The winning model is selected
    using cross-validation ``selection_metric`` (avoiding test-set selection
    bias) and can be saved as a joblib artefact.
    """

    def __init__(
        self,
        config: PipelineConfig,
        use_class_weights: bool = False,
        selection_metric: str = "average_precision",
    ) -> None:
        """Initialise ModelTrainer with four pre-configured classifiers.

        Args:
            config: Pipeline configuration providing ``random_state`` and
                ``cv_folds``.
            use_class_weights: Whether to use class weights instead of SMOTE.
            selection_metric: CV metric used by ``get_best_model()``
                (``"average_precision"`` for PR-AUC or ``"roc_auc"`` for AUC-ROC).
        """
        if selection_metric not in {"average_precision", "roc_auc"}:
            raise ValueError(
                "selection_metric must be 'average_precision' or 'roc_auc'"
            )
        self.config: PipelineConfig = config
        self.use_class_weights: bool = use_class_weights
        self.selection_metric: str = selection_metric
        self.models: Dict[str, Any] = self._build_models()
        self.cv_results: Dict[str, Dict[str, Any]] = {}
        self.evaluation_results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_train_unresampled: Optional[np.ndarray] = None,
        y_train_unresampled: Optional[np.ndarray] = None,
        X_train_raw: Optional[pd.DataFrame] = None,
        y_train_raw: Optional[pd.Series] = None,
        column_transformer_factory: Optional[Callable[[], ColumnTransformer]] = None,
        use_smote_in_cv: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Fit every model on the training set and run cross-validation.

        When ``X_train_raw``, ``y_train_raw``, and ``column_transformer_factory``
        are supplied, CV fits preprocessing, SMOTE (if enabled), and the
        estimator strictly inside each fold for completely leak-free validation.
        """
        if self.use_class_weights:
            neg_count = int(np.sum(y_train == 0))
            pos_count = int(np.sum(y_train == 1))
            ratio = neg_count / max(pos_count, 1)
            if "XGBoost" in self.models:
                self.models["XGBoost"].set_params(scale_pos_weight=ratio)
                logger.info("Set XGBoost scale_pos_weight = %.4f", ratio)

        for name, model in self.models.items():
            logger.info("Training %s ...", name)
            model.fit(X_train, y_train)

            if (
                X_train_raw is not None
                and y_train_raw is not None
                and column_transformer_factory is not None
            ):
                logger.info(
                    "Running leak-free CV (prep%s inside folds) for %s",
                    " + SMOTE" if use_smote_in_cv else "",
                    name,
                )
                cv_result = self._cross_validate(
                    model,
                    X_train_raw,
                    y_train_raw.to_numpy()
                    if isinstance(y_train_raw, pd.Series)
                    else y_train_raw,
                    use_smote=use_smote_in_cv,
                    column_transformer_factory=column_transformer_factory,
                )
            elif X_train_unresampled is not None and y_train_unresampled is not None:
                logger.info(
                    "Running CV on unresampled data with SMOTE inside folds for %s",
                    name,
                )
                cv_result = self._cross_validate(
                    model, X_train_unresampled, y_train_unresampled, use_smote=True
                )
            else:
                logger.info("Running standard CV on training data for %s", name)
                cv_result = self._cross_validate(
                    model, X_train, y_train, use_smote=False
                )

            self.cv_results[name] = cv_result

            logger.info(
                "%s — CV AUC-ROC: %.4f | CV PR-AUC: %.4f (selected %s: %.4f +/- %.4f)",
                name,
                cv_result["roc_auc_mean"],
                cv_result["pr_auc_mean"],
                self.selection_metric,
                cv_result["mean"],
                cv_result["std"],
            )

        return self.cv_results

    def evaluate_all(
        self, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate every trained model on the held-out test set."""
        for name, model in self.models.items():
            metrics = self._compute_metrics(model, X_test, y_test)
            self.evaluation_results[name] = metrics

        self._log_comparison_table()
        return self.evaluation_results

    def get_best_model(self) -> Tuple[str, Any]:
        """Select the best model by CV ``selection_metric`` (not test-set score).

        Returns:
            Tuple of ``(model_name, model_instance)``.

        Raises:
            RuntimeError: If neither ``train_all`` nor ``evaluate_all`` has run.
        """
        if not self.cv_results:
            raise RuntimeError(
                "No cross-validation results available. "
                "Call train_all() before get_best_model()."
            )

        best_name: str = max(
            self.cv_results,
            key=lambda n: self.cv_results[n]["mean"],
        )
        best_model = self.models[best_name]

        logger.info(
            "Best model (by CV %s): %s (CV %.4f)",
            self.selection_metric,
            best_name,
            self.cv_results[best_name]["mean"],
        )
        return best_name, best_model

    def save_model(self, model: Any, path: Optional[str] = None) -> None:
        """Serialise a trained model to disk with joblib."""
        save_path: str = path or self.config.model_save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)

        file_size_kb = os.path.getsize(save_path) / 1024
        logger.info("Model saved to %s (%.1f KB)", save_path, file_size_kb)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_models(self) -> Dict[str, Any]:
        """Construct the four classifier instances."""
        rs: int = self.config.random_state
        use_cw = self.use_class_weights

        return {
            "LogisticRegression": LogisticRegression(
                C=0.01,
                penalty="l2",
                max_iter=1000,
                solver="lbfgs",
                random_state=rs,
                class_weight="balanced" if use_cw else None,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=5,
                random_state=rs,
                class_weight="balanced" if use_cw else None,
            ),
            "XGBoost": XGBClassifier(
                learning_rate=0.05,
                max_depth=3,
                n_estimators=200,
                random_state=rs,
                eval_metric="logloss",
            ),
            "LightGBM": LGBMClassifier(
                learning_rate=0.01,
                max_depth=6,
                n_estimators=200,
                num_leaves=63,
                random_state=rs,
                verbose=-1,
                is_unbalance=use_cw,
            ),
        }

    def _cross_validate(
        self,
        model: Any,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        use_smote: bool = False,
        column_transformer_factory: Optional[Callable[[], ColumnTransformer]] = None,
    ) -> Dict[str, Any]:
        """Run stratified k-fold cross-validation for a single model."""
        skf = StratifiedKFold(
            n_splits=self.config.cv_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )

        estimator = clone(model)
        if use_smote:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline

            steps = []
            if column_transformer_factory is not None:
                steps.append(("prep", column_transformer_factory()))
            steps.append(
                (
                    "smote",
                    SMOTE(
                        random_state=self.config.random_state,
                        k_neighbors=self.config.smote_k_neighbors,
                    ),
                )
            )
            steps.append(("model", estimator))
            cv_model = ImbPipeline(steps)
        elif column_transformer_factory is not None:
            cv_model = Pipeline(
                [("prep", column_transformer_factory()), ("model", estimator)]
            )
        else:
            cv_model = estimator

        cv_out = cross_validate(
            cv_model,
            X,
            y,
            cv=skf,
            scoring=["roc_auc", "average_precision"],
        )

        roc_scores = cv_out["test_roc_auc"]
        pr_scores = cv_out["test_average_precision"]
        selected_scores = (
            pr_scores if self.selection_metric == "average_precision" else roc_scores
        )

        return {
            "mean": float(np.mean(selected_scores)),
            "std": float(np.std(selected_scores)),
            "per_fold_scores": selected_scores.tolist(),
            "roc_auc_mean": float(np.mean(roc_scores)),
            "roc_auc_std": float(np.std(roc_scores)),
            "pr_auc_mean": float(np.mean(pr_scores)),
            "pr_auc_std": float(np.std(pr_scores)),
        }

    @staticmethod
    def _compute_metrics(
        model: Any, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, Any]:
        """Compute classification metrics on a test set."""
        y_pred: np.ndarray = model.predict(X_test)
        y_proba: np.ndarray = model.predict_proba(X_test)[:, 1]

        return {
            "auc_roc": float(roc_auc_score(y_test, y_proba)),
            "pr_auc": float(average_precision_score(y_test, y_proba)),
            "f1": float(f1_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "log_loss": float(log_loss(y_test, y_proba)),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

    def _log_comparison_table(self) -> None:
        """Log a formatted comparison table of all evaluation results."""
        header = (
            f"{'Model':<22} {'AUC-ROC':>8} {'PR-AUC':>8} "
            f"{'F1':>8} {'Prec':>8} {'Recall':>8} {'LogLoss':>8}"
        )
        separator = "-" * len(header)

        logger.info("\n%s\n%s", header, separator)

        for name, metrics in self.evaluation_results.items():
            row = (
                f"{name:<22} "
                f"{metrics['auc_roc']:>8.4f} "
                f"{metrics['pr_auc']:>8.4f} "
                f"{metrics['f1']:>8.4f} "
                f"{metrics['precision']:>8.4f} "
                f"{metrics['recall']:>8.4f} "
                f"{metrics['log_loss']:>8.4f}"
            )
            logger.info(row)

        logger.info(separator)
