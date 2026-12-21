"""DataCleaner class for the credit risk ML pipeline.

Handles stateless cleaning: identifier/sparse column dropping, date parsing,
known numeric/boolean dtype coercion, categorical missing-value filling, and
string standardisation. Outlier capping and numeric median imputation are
performed inside the fitted Preprocessor to prevent train/test leakage.
"""

import logging
from typing import Tuple

import pandas as pd

from ml.src.config import PipelineConfig

logger = logging.getLogger(__name__)

# Known numeric fields that may arrive as all-None (object dtype) in API payloads.
KNOWN_NUMERIC_COLUMNS = frozenset(
    {
        "loanamount",
        "totaldue",
        "termdays",
        "longitude_gps",
        "latitude_gps",
        "prev_loan_count",
        "prev_total_borrowed",
        "prev_avg_loan_amount",
        "prev_max_loan_amount",
        "prev_avg_totaldue",
        "prev_avg_term_days",
        "prev_late_repayment_count",
        "prev_late_repayment_ratio",
        "prev_repayment_speed_avg",
        "ussd_bank_usage",
        "monthly_airtime_spend",
        "annual_income",
        "loan_amount",
        "previous_loans_count",
        "previous_late_payments",
    }
)

# Known boolean fields that may arrive as all-None (object dtype) in API payloads.
KNOWN_BOOL_COLUMNS = frozenset(
    {
        "has_bvn",
        "active_betting_account",
    }
)


class DataCleaner:
    """Performs stateless cleaning of raw features for ML modelling.

    Responsibilities:
        - Drop identifier columns and highly sparse variables.
        - Parse date columns to standard datetimes.
        - Coerce known numeric and boolean columns so all-None API payloads
          are never imputed as categorical strings.
        - Fill missing values in categorical columns with 'Unknown' while
          leaving numeric NaNs for the fitted Preprocessor imputer.
        - Standardise categorical string values (strip + lowercase).
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise with pipeline config.

        Args:
            config: Pipeline configuration settings.
        """
        self.config: PipelineConfig = config

    def clean(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Orchestrate the stateless cleaning pipeline.

        Args:
            X: Input features DataFrame.
            y: Input target Series.

        Returns:
            Tuple of cleaned (X, y).
        """
        initial_shape = X.shape
        logger.info("Cleaning features: starting shape %s", initial_shape)

        X_clean = X.copy()

        # Step 1: Drop sparse columns
        X_clean = self._drop_sparse_columns(X_clean)

        # Step 2: Drop identifiers
        X_clean = self._drop_identifiers(X_clean)

        # Step 3: Parse date columns BEFORE missing-value / string handling
        X_clean = self._parse_dates(X_clean)

        # Step 4: Coerce known numeric/bool columns to prevent 'Unknown' fills
        X_clean = self._coerce_known_dtypes(X_clean)

        # Step 5: Handle missing values in categorical columns only
        X_clean = self._handle_missing_values(X_clean)

        # Step 6: Standardise string values in categorical columns
        for col in X_clean.select_dtypes(include=["object"]).columns:
            X_clean[col] = X_clean[col].astype(str).str.strip().str.lower()

        logger.info(
            "Cleaning complete: shape changed from %s to %s",
            initial_shape,
            X_clean.shape,
        )
        return X_clean, y

    def _drop_sparse_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns listed as sparse in config."""
        cols_to_drop = [col for col in self.config.columns_to_drop if col in df.columns]
        if cols_to_drop:
            logger.info("Dropping sparse columns: %s", cols_to_drop)
            df = df.drop(columns=cols_to_drop)
        return df

    def _drop_identifiers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop ID and metadata columns."""
        cols_to_drop = [col for col in self.config.identifiers if col in df.columns]
        if cols_to_drop:
            logger.info("Dropping identifier columns: %s", cols_to_drop)
            df = df.drop(columns=cols_to_drop)
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns matching date name patterns to datetime objects."""
        df = df.copy()
        date_keywords = ["date", "birth", "creation", "approved"]

        for col in df.columns:
            if any(kw in col.lower() for kw in date_keywords):
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    logger.debug("Parsing date column: %s", col)
                    df[col] = pd.to_datetime(df[col], errors="coerce")

        return df

    def _coerce_known_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce known numeric and boolean columns so None values stay missing."""
        df = df.copy()

        for col in df.columns:
            if col in KNOWN_NUMERIC_COLUMNS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif col in KNOWN_BOOL_COLUMNS:
                if pd.api.types.is_bool_dtype(df[col]):
                    continue
                mapped = df[col].map(
                    {
                        True: 1.0,
                        False: 0.0,
                        1: 1.0,
                        0: 0.0,
                        "true": 1.0,
                        "false": 0.0,
                        "True": 1.0,
                        "False": 0.0,
                    }
                )
                df[col] = pd.to_numeric(mapped, errors="coerce")

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values in categorical columns with 'Unknown'.

        Numeric and boolean NaNs are intentionally preserved so the fitted
        Preprocessor's SimpleImputer computes medians strictly on training data.
        """
        df = df.copy()

        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            if col in KNOWN_NUMERIC_COLUMNS or col in KNOWN_BOOL_COLUMNS:
                continue
            null_count = df[col].isnull().sum()
            if null_count > 0:
                df[col] = df[col].fillna("Unknown")
                logger.debug(
                    "Imputed %d missing values in categorical '%s' with 'Unknown'",
                    null_count,
                    col,
                )

        return df
