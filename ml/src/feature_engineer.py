"""FeatureEngineer class for the credit risk ML pipeline.

Engineers domain-specific credit scoring features (e.g. age, loan ratios,
repayment reliability, and loan escalation flags) and drops raw timestamps.
"""

import logging

import numpy as np
import pandas as pd

from ml.src.config import PipelineConfig

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Derives predictive credit risk features from raw and cleaned columns.

    Designed to handle different datasets by checking column availability
    before applying transformations.
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise with pipeline config.

        Args:
            config: Pipeline configuration settings.
        """
        self.config: PipelineConfig = config

    def engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        """Orchestrate all feature engineering steps.

        Args:
            X: Input DataFrame after cleaning.

        Returns:
            DataFrame with newly engineered features.
        """
        df = X.copy()

        # Step 1: Create age feature
        df = self._create_age_feature(df)

        # Step 2: Create loan-to-fee ratio
        df = self._create_loan_ratios(df)

        # Step 3: Create repeat customer flag
        df = self._create_repeat_flag(df)

        # Step 4: Create loan processing delay feature
        df = self._create_processing_time(df)

        # Step 5: Create repayment and history escalation features
        df = self._create_repayment_features(df)

        # Step 5.5: Engineer Nigerian specific features (if available)
        df = self._engineer_nigerian_features(df)

        # Step 6: Drop raw timestamp and non-predictive sequence columns
        df = self._drop_raw_dates(df)

        return df

    def _create_age_feature(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate applicant age at application time in years.

        Age = (approveddate - birthdate) in days / 365.25.
        Missing values are left as NaN for the training-fitted Preprocessor
        imputer to fill without train/test leakage.
        """
        if "approveddate" in df.columns and "birthdate" in df.columns:
            logger.info("Engineering feature: age")
            diff_days = (df["approveddate"] - df["birthdate"]).dt.days
            df["age"] = diff_days / 365.25
        return df

    def _create_loan_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate the ratio of interest/fee to the principal loan amount."""
        if "totaldue" in df.columns and "loanamount" in df.columns:
            logger.info("Engineering feature: loan_fee_ratio")
            loan_amt = pd.to_numeric(df["loanamount"], errors="coerce").replace(
                0, np.nan
            )
            total_due = pd.to_numeric(df["totaldue"], errors="coerce")
            df["loan_fee_ratio"] = ((total_due - loan_amt) / loan_amt).fillna(0.0)
        return df

    def _create_repeat_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create binary indicator for repeat borrowers.

        Uses ``loannumber > 1`` during training and falls back to
        ``prev_loan_count > 0`` at API inference time when ``loannumber``
        is not provided by the request schema.
        """
        if "loannumber" in df.columns:
            logger.info("Engineering feature: is_repeat_customer (from loannumber)")
            df["is_repeat_customer"] = (df["loannumber"] > 1).astype(np.int64)
        elif "prev_loan_count" in df.columns:
            logger.info(
                "Engineering feature: is_repeat_customer (from prev_loan_count)"
            )
            prev_count = pd.to_numeric(df["prev_loan_count"], errors="coerce").fillna(0)
            df["is_repeat_customer"] = (prev_count > 0).astype(np.int64)
        return df

    def _create_processing_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate application processing duration in days."""
        if "approveddate" in df.columns and "creationdate" in df.columns:
            logger.info("Engineering feature: days_since_creation")
            df["days_since_creation"] = (
                df["approveddate"] - df["creationdate"]
            ).dt.days
            df["days_since_creation"] = df["days_since_creation"].fillna(0.0)
        return df

    def _create_repayment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive repayment risk features based on previous loan history."""
        if "prev_late_repayment_ratio" in df.columns:
            logger.info("Engineering feature: prev_repayment_reliability")
            late_ratio = pd.to_numeric(
                df["prev_late_repayment_ratio"], errors="coerce"
            )
            df["prev_repayment_reliability"] = (1.0 - late_ratio).fillna(1.0)

        if "loanamount" in df.columns and "prev_avg_loan_amount" in df.columns:
            logger.info(
                "Engineering features: loan_amount_vs_prev_avg & loan_escalation_flag"
            )
            loan_amt = pd.to_numeric(df["loanamount"], errors="coerce")
            prev_avg = pd.to_numeric(df["prev_avg_loan_amount"], errors="coerce")
            ratio = loan_amt / prev_avg.replace(0, np.nan)
            df["loan_amount_vs_prev_avg"] = ratio.replace(
                [np.inf, -np.inf], 1.0
            ).fillna(1.0)
            df["loan_escalation_flag"] = (
                df["loan_amount_vs_prev_avg"] > 1.5
            ).astype(np.int64)

        return df

    def _engineer_nigerian_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features specific to the Nigerian lending context.

        Uses ``pd.to_numeric(errors='coerce')`` so omitted/NaN optional fields
        never raise TypeError during arithmetic.
        """
        loan_col = "loan_amount" if "loan_amount" in df.columns else "loanamount"

        if loan_col in df.columns and "annual_income" in df.columns:
            loan_amt = pd.to_numeric(df[loan_col], errors="coerce")
            annual_inc = pd.to_numeric(df["annual_income"], errors="coerce").replace(
                0, np.nan
            )
            df["debt_to_income_ratio"] = (loan_amt / annual_inc).fillna(0.0)
            logger.info("Engineered: debt_to_income_ratio")

        if "monthly_airtime_spend" in df.columns and "annual_income" in df.columns:
            airtime = pd.to_numeric(df["monthly_airtime_spend"], errors="coerce")
            annual_inc = pd.to_numeric(df["annual_income"], errors="coerce")
            monthly_income = (annual_inc / 12.0).replace(0, np.nan)
            df["airtime_to_income_ratio"] = (airtime / monthly_income).fillna(0.0)
            logger.info("Engineered: airtime_to_income_ratio")

        if (
            "previous_late_payments" in df.columns
            and "previous_loans_count" in df.columns
        ):
            late_pay = pd.to_numeric(df["previous_late_payments"], errors="coerce")
            prev_loans = pd.to_numeric(
                df["previous_loans_count"], errors="coerce"
            ).replace(0, 1)
            df["late_payment_rate"] = (late_pay / prev_loans).fillna(0.0)
            logger.info("Engineered: late_payment_rate")

        return df

    def _drop_raw_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop datetime objects and raw loan sequence numbers."""
        cols_to_drop = [
            col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])
        ]

        non_predictive = ["loannumber", "referredby"]
        for col in non_predictive:
            if col in df.columns:
                cols_to_drop.append(col)

        if cols_to_drop:
            logger.info("Dropping raw datetime and sequence columns: %s", cols_to_drop)
            df = df.drop(columns=cols_to_drop)

        return df
