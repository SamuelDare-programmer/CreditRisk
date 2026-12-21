"""Preprocessor module for the credit risk ML pipeline.

Handles feature type detection, column transformations (imputation, fitted
IQR winsorisation, scaling, encoding), and SMOTE-based class rebalancing
for training data.
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from ml.src.config import PipelineConfig

logger = logging.getLogger(__name__)


class IQRWinsoriser(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Fits per-column IQR outlier caps on training data and clips at transform time."""

    def __init__(self, factor: float = 1.5, min_unique: int = 10) -> None:
        self.factor = factor
        self.min_unique = min_unique

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        n_cols = arr.shape[1]
        self.n_features_in_ = n_cols
        self.lower_bounds_ = np.full(n_cols, -np.inf, dtype=float)
        self.upper_bounds_ = np.full(n_cols, np.inf, dtype=float)

        for i in range(n_cols):
            col = arr[:, i]
            valid = col[~np.isnan(col)]
            if valid.size == 0 or np.unique(valid).size <= self.min_unique:
                continue
            q1, q3 = np.percentile(valid, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                self.lower_bounds_[i] = q1 - self.factor * iqr
                self.upper_bounds_[i] = q3 + self.factor * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


class Preprocessor:
    """Preprocesses credit risk data via column transformations and SMOTE.

    Responsibilities:
        - Auto-detect feature types (numeric, categorical, binary) from
          the training DataFrame if not explicitly provided in config.
        - Build a sklearn ColumnTransformer that applies imputation, fitted
          IQR winsorisation, scaling, and encoding:
            * Imputation (median) + IQRWinsoriser + StandardScaler to numeric
            * Imputation (constant) + OneHotEncoder to categorical
            * Imputation (most_frequent) + OrdinalEncoder to binary
        - Apply SMOTE resampling to the *training* set only.
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise the Preprocessor."""
        self.config: PipelineConfig = config
        self.column_transformer: Optional[ColumnTransformer] = None
        self.numeric_features: List[str] = list(config.numeric_features)
        self.categorical_features: List[str] = list(config.categorical_features)
        self.binary_features: List[str] = list(config.binary_features)
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self, X_train: pd.DataFrame, y_train: pd.Series, use_smote: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit the column transformer on training data, then optionally apply SMOTE."""
        if not (
            self.numeric_features or self.categorical_features or self.binary_features
        ):
            self._detect_feature_types(X_train)

        self._filter_feature_groups(X_train)

        logger.info(
            "Feature groups — numeric: %d, categorical: %d, binary: %d",
            len(self.numeric_features),
            len(self.categorical_features),
            len(self.binary_features),
        )

        self.column_transformer = self._build_column_transformer()
        X_train_transformed: np.ndarray = self.column_transformer.fit_transform(X_train)
        self._is_fitted = True

        logger.info("Transformed training shape: %s", X_train_transformed.shape)

        if not use_smote:
            logger.info("SMOTE is disabled. Returning transformed features directly.")
            self._log_class_distribution(y_train, label="Training Target")
            return X_train_transformed, y_train.to_numpy()

        self._log_class_distribution(y_train, label="Before SMOTE")

        smote = SMOTE(
            random_state=self.config.random_state,
            k_neighbors=self.config.smote_k_neighbors,
        )
        X_resampled, y_resampled = smote.fit_resample(X_train_transformed, y_train)

        self._log_class_distribution(y_resampled, label="After SMOTE")

        return (
            X_resampled,
            y_resampled.to_numpy()
            if isinstance(y_resampled, pd.Series)
            else y_resampled,
        )

    def build_unfitted_transformer(
        self, X_sample: Optional[pd.DataFrame] = None
    ) -> ColumnTransformer:
        """Return a fresh unfitted ColumnTransformer for leak-free CV pipelines."""
        if X_sample is not None and not (
            self.numeric_features or self.categorical_features or self.binary_features
        ):
            self._detect_feature_types(X_sample)
            self._filter_feature_groups(X_sample)
        return self._build_column_transformer()

    def transform(self, X_test: pd.DataFrame) -> np.ndarray:
        """Transform data using the already-fitted ColumnTransformer."""
        if not self._is_fitted or self.column_transformer is None:
            raise RuntimeError(
                "Preprocessor has not been fitted. "
                "Call fit_transform() before transform()."
            )

        X_test_transformed: np.ndarray = self.column_transformer.transform(X_test)
        logger.info("Transformed test shape: %s", X_test_transformed.shape)
        return X_test_transformed

    def get_feature_names(self) -> List[str]:
        """Return feature names produced by the fitted ColumnTransformer."""
        if not self._is_fitted or self.column_transformer is None:
            raise RuntimeError(
                "Preprocessor has not been fitted. "
                "Call fit_transform() before get_feature_names()."
            )
        return list(self.column_transformer.get_feature_names_out())

    def save(self, path: Optional[str] = None) -> None:
        """Persist the fitted ColumnTransformer to disk via joblib."""
        if not self._is_fitted or self.column_transformer is None:
            raise RuntimeError(
                "Preprocessor has not been fitted. "
                "Call fit_transform() before save()."
            )

        save_path: str = path or self.config.preprocessor_save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(
            {
                "column_transformer": self.column_transformer,
                "numeric_features": self.numeric_features,
                "categorical_features": self.categorical_features,
                "binary_features": self.binary_features,
            },
            save_path,
        )
        file_size_kb = os.path.getsize(save_path) / 1024
        logger.info("Preprocessor saved to %s (%.1f KB)", save_path, file_size_kb)

    @classmethod
    def load(cls, path: str, config: Optional[PipelineConfig] = None) -> "Preprocessor":
        """Load a previously saved Preprocessor from disk."""
        artefact: Dict = joblib.load(path)
        resolved_config = config or PipelineConfig()
        instance = cls(resolved_config)
        instance.column_transformer = artefact["column_transformer"]
        instance.numeric_features = artefact["numeric_features"]
        instance.categorical_features = artefact["categorical_features"]
        instance.binary_features = artefact["binary_features"]
        instance._is_fitted = True
        logger.info("Preprocessor loaded from %s", path)
        return instance

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _filter_feature_groups(self, X: pd.DataFrame) -> None:
        self.numeric_features = [c for c in self.numeric_features if c in X.columns]
        self.categorical_features = [
            c for c in self.categorical_features if c in X.columns
        ]
        self.binary_features = [c for c in self.binary_features if c in X.columns]

    def _detect_feature_types(self, X: pd.DataFrame) -> None:
        """Auto-detect numeric, categorical, and binary feature types.

        Uses pandas type checks so integer widths (e.g. Windows int32 vs
        Linux int64) are handled identically across platforms.
        """
        self.numeric_features = []
        self.categorical_features = []
        self.binary_features = []

        for col in X.columns:
            series = X[col]
            if pd.api.types.is_bool_dtype(series):
                self.binary_features.append(col)
            elif pd.api.types.is_numeric_dtype(series):
                self.numeric_features.append(col)
            elif (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_categorical_dtype(series)
                or pd.api.types.is_string_dtype(series)
            ):
                if series.nunique(dropna=True) <= 2:
                    self.binary_features.append(col)
                else:
                    self.categorical_features.append(col)

        logger.info(
            "Auto-detected features — numeric: %s, categorical: %s, binary: %s",
            self.numeric_features,
            self.categorical_features,
            self.binary_features,
        )

    def _build_column_transformer(self) -> ColumnTransformer:
        """Construct an unfitted ColumnTransformer from feature groups."""
        transformers = []

        if self.numeric_features:
            numeric_transformer = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("winsoriser", IQRWinsoriser()),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", numeric_transformer, self.numeric_features))

        if self.categorical_features:
            categorical_transformer = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="constant", fill_value="Unknown"),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            drop="first", sparse_output=False, handle_unknown="ignore"
                        ),
                    ),
                ]
            )
            transformers.append(
                ("cat", categorical_transformer, self.categorical_features)
            )

        if self.binary_features:
            binary_transformer = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "ordinal",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]
            )
            transformers.append(("bin", binary_transformer, self.binary_features))

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        )

    @staticmethod
    def _log_class_distribution(y: np.ndarray | pd.Series, label: str = "") -> None:
        """Log the value-count distribution of the target variable."""
        series = pd.Series(y)
        counts = series.value_counts().to_dict()
        total = len(series)
        logger.info("%s — class distribution: %s (total: %d)", label, counts, total)
