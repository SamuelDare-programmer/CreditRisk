"""End-to-end credit risk model training pipeline.

Orchestrates data loading, stateless cleaning, feature engineering, stratified
splitting, leak-free preprocessing + CV, model training, evaluation, and
artefact persistence.
"""

import argparse
import logging
from typing import Any, Dict, Optional, Type

import numpy as np
from sklearn.model_selection import train_test_split

from ml.src.config import PipelineConfig
from ml.src.data_cleaner import DataCleaner
from ml.src.data_loader import (
    AfricanCreditLoader,
    DataLoader,
    SuperLenderLoader,
    SyntheticLoader,
)
from ml.src.feature_engineer import FeatureEngineer
from ml.src.model_trainer import ModelTrainer
from ml.src.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# Mapping from CLI dataset names to loader classes
_LOADER_REGISTRY: Dict[str, Type[DataLoader]] = {
    "superlender": SuperLenderLoader,
    "african_credit": AfricanCreditLoader,
    "synthetic": SyntheticLoader,
}


class CreditRiskPipeline:
    """Orchestrates the full credit risk model training pipeline."""

    def __init__(
        self,
        dataset_name: str,
        config: Optional[PipelineConfig] = None,
        imbalance_strategy: str = "smote",
        selection_metric: str = "average_precision",
    ) -> None:
        self.dataset_name: str = dataset_name
        self.config: PipelineConfig = config or PipelineConfig()
        self.imbalance_strategy: str = imbalance_strategy.lower()

        self.loader: DataLoader = self._get_loader(dataset_name, self.config)
        self.cleaner: DataCleaner = DataCleaner(self.config)
        self.feature_engineer: FeatureEngineer = FeatureEngineer(self.config)
        self.preprocessor: Preprocessor = Preprocessor(self.config)

        use_cw = self.imbalance_strategy == "class_weight"
        self.trainer: ModelTrainer = ModelTrainer(
            self.config,
            use_class_weights=use_cw,
            selection_metric=selection_metric,
        )

        logger.info(
            "Pipeline initialised for dataset '%s' with strategy '%s'",
            self.dataset_name,
            self.imbalance_strategy,
        )

    def run(self) -> Dict[str, Any]:
        """Execute the full end-to-end leak-free pipeline."""
        # 1. Load data
        logger.info("Stage 1/9 — Loading data ...")
        X, y = self.loader.load()
        logger.info("Loaded %d samples with %d features", X.shape[0], X.shape[1])

        # 2. Stateless cleaning
        logger.info("Stage 2/9 — Cleaning data (stateless) ...")
        X, y = self.cleaner.clean(X, y)
        logger.info("Post-cleaning shape: %s", X.shape)

        # 3. Engineer features
        logger.info("Stage 3/9 — Engineering features ...")
        X = self.feature_engineer.engineer(X)
        logger.info("Post-engineering shape: %s", X.shape)

        # 4. Stratified train/test split (BEFORE any statistical fitting)
        logger.info("Stage 4/9 — Splitting data ...")
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )
        logger.info(
            "Train: %d samples, Test: %d samples",
            X_train.shape[0],
            X_test.shape[0],
        )

        # 5. Fit preprocessor on X_train only (+ SMOTE if enabled)
        logger.info("Stage 5/9 — Preprocessing (train) ...")
        use_smote = self.imbalance_strategy == "smote"
        X_train_processed, y_train_resampled = self.preprocessor.fit_transform(
            X_train, y_train, use_smote=use_smote
        )

        # Unresampled transformed training data for SHAP background reference
        X_train_unresampled = self.preprocessor.transform(X_train)

        # 6. Transform test data (no SMOTE)
        logger.info("Stage 6/9 — Transforming test data ...")
        X_test_processed = self.preprocessor.transform(X_test)

        # 7. Train all models with leak-free CV (prep + SMOTE inside each fold)
        logger.info("Stage 7/9 — Training models ...")
        cv_results = self.trainer.train_all(
            X_train_processed,
            y_train_resampled,
            X_train_raw=X_train,
            y_train_raw=y_train,
            column_transformer_factory=lambda: (
                self.preprocessor.build_unfitted_transformer(X_train)
            ),
            use_smote_in_cv=use_smote,
        )

        # 8. Evaluate all models on held-out test set
        logger.info("Stage 8/9 — Evaluating models ...")
        evaluation_results = self.trainer.evaluate_all(X_test_processed, y_test)

        # 9. Select best model by CV score and save artefacts
        logger.info("Stage 9/9 — Saving artefacts ...")
        best_name, best_model = self.trainer.get_best_model()
        self.trainer.save_model(best_model, self.config.model_save_path)
        self.preprocessor.save(self.config.preprocessor_save_path)

        from ml.src.shap_explainer import SHAPExplainer

        logger.info("Building SHAPExplainer ...")
        rng = np.random.default_rng(self.config.random_state)
        sample_size = min(100, X_train_unresampled.shape[0])
        sample_idx = rng.choice(
            X_train_unresampled.shape[0], size=sample_size, replace=False
        )
        background_data = X_train_unresampled[sample_idx]
        explainer = SHAPExplainer(best_model, self.preprocessor, background_data)
        explainer.save(self.config.explainer_save_path)

        # Sanity-check SHAP explanation on a sample test borrower
        try:
            logger.info("Testing SHAP explanation on a sample test borrower ...")
            sample_borrower = X_test.iloc[[0]]
            explanation = explainer.explain(sample_borrower)
            logger.info("SHAP Top Risk Factors for sample applicant: %s", explanation)
        except Exception as e:
            logger.warning("Failed to run test SHAP explanation: %s", e)

        best_auc = evaluation_results[best_name]["auc_roc"]
        best_pr_auc = evaluation_results[best_name]["pr_auc"]
        logger.info(
            "Pipeline complete — Best model: %s | Test AUC-ROC: %.4f | "
            "Test PR-AUC: %.4f",
            best_name,
            best_auc,
            best_pr_auc,
        )

        return {
            "cv_results": cv_results,
            "evaluation_results": evaluation_results,
            "best_model_name": best_name,
            "best_auc_roc": best_auc,
            "best_pr_auc": best_pr_auc,
        }

    @staticmethod
    def _get_loader(name: str, config: PipelineConfig) -> DataLoader:
        loader_cls = _LOADER_REGISTRY.get(name)
        if loader_cls is None:
            valid = ", ".join(sorted(_LOADER_REGISTRY.keys()))
            raise ValueError(f"Unknown dataset '{name}'. Choose from: {valid}")
        return loader_cls(config)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Train and evaluate credit risk models.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["superlender", "african_credit", "synthetic"],
        default="superlender",
        help="Dataset to use for training (default: superlender).",
    )
    parser.add_argument(
        "--imbalance",
        type=str,
        choices=["smote", "class_weight", "none"],
        default="smote",
        help="Imbalance strategy to use (default: smote).",
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        choices=["average_precision", "roc_auc"],
        default="average_precision",
        help="CV metric used to select the best model (default: average_precision).",
    )

    args = parser.parse_args()

    pipeline_config = PipelineConfig()
    pipeline = CreditRiskPipeline(
        dataset_name=args.dataset,
        config=pipeline_config,
        imbalance_strategy=args.imbalance,
        selection_metric=args.selection_metric,
    )
    results = pipeline.run()

    logger.info(
        "Final results — Best: %s, Test AUC-ROC: %.4f, Test PR-AUC: %.4f",
        results["best_model_name"],
        results["best_auc_roc"],
        results["best_pr_auc"],
    )
