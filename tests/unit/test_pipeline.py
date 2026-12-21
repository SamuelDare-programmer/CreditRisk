"""Unit tests for the credit risk preprocessing and model training pipeline.

Tests stateless data cleaning, feature engineering, leak-free preprocessing
(including int32 detection and fitted IQRWinsoriser), model training, and
single-pass SHAP explainability.
"""

import base64
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml.src.config import PipelineConfig
from ml.src.data_cleaner import DataCleaner
from ml.src.feature_engineer import FeatureEngineer
from ml.src.model_trainer import ModelTrainer
from ml.src.preprocessor import Preprocessor
from ml.src.shap_explainer import SHAPExplainer


@pytest.fixture
def sample_config() -> PipelineConfig:
    """Fixture to provide a clean PipelineConfig instance."""
    return PipelineConfig()


@pytest.fixture
def mock_raw_df() -> pd.DataFrame:
    """Fixture to provide a mock raw DataFrame with missing values and outliers."""
    return pd.DataFrame(
        {
            "customerid": ["id_1", "id_2", "id_3", "id_4", "id_5"],
            "systemloanid": [101, 102, 103, 104, 105],
            "loannumber": [1, 2, 5, 1, 3],
            "loanamount": [10000.0, 15000.0, 20000.0, 100000.0, 12000.0],
            "totaldue": [11500.0, 17250.0, 23000.0, 115000.0, 13800.0],
            "termdays": [30, 30, 60, 30, 15],
            "bank_account_type": ["Savings", "Other", None, "Savings", "Savings"],
            "bank_name_clients": [
                "GT Bank",
                "Access Bank",
                "GT Bank",
                "UBA",
                "Fidelity",
            ],
            "employment_status_clients": [
                "Permanent",
                None,
                "Self-Employed",
                "Permanent",
                "Permanent",
            ],
            "bank_branch_clients": [None, None, "Ikeja", None, None],
            "level_of_education_clients": [None, "Graduate", None, None, None],
            "referredby": [None, None, None, "ref_123", None],
            "longitude_gps": [3.4, 3.5, 3.4, 3.6, 3.4],
            "latitude_gps": [6.5, 6.4, 6.5, 6.6, 6.5],
            "approveddate": pd.to_datetime(
                ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05"]
            ),
            "creationdate": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-04", "2023-01-04"]
            ),
            "birthdate": pd.to_datetime(
                ["1990-01-01", "1985-05-12", "1995-09-30", "1980-04-15", "1988-11-22"]
            ),
            "prev_late_repayment_ratio": [0.0, 0.5, 0.0, 1.0, 0.25],
            "prev_avg_loan_amount": [0.0, 10000.0, 15000.0, 8000.0, 12000.0],
        }
    )


def test_data_cleaner_stateless(sample_config, mock_raw_df):
    """Test stateless drops, date parsing, numeric coercion, and casing."""
    df = mock_raw_df.copy()
    # Simulate omitted optional Nigerian numeric/bool fields in API payload
    df["annual_income"] = None
    df["monthly_airtime_spend"] = None
    df["ussd_bank_usage"] = None
    df["has_bvn"] = None
    df["active_betting_account"] = None
    df.loc[0, "loanamount"] = np.nan

    cleaner = DataCleaner(sample_config)
    y = pd.Series([0, 1, 0, 1, 0])
    X_clean, _ = cleaner.clean(df, y)

    for col in sample_config.columns_to_drop:
        assert col not in X_clean.columns
    for col in sample_config.identifiers:
        assert col not in X_clean.columns

    # Categoricals filled and lowercased
    assert X_clean["bank_account_type"].iloc[2] == "unknown"
    assert X_clean["employment_status_clients"].iloc[1] == "unknown"

    # Numeric NaNs preserved (not imputed with dataset stats or "unknown")
    assert pd.isna(X_clean["loanamount"].iloc[0])
    assert pd.api.types.is_numeric_dtype(X_clean["annual_income"])
    assert pd.api.types.is_numeric_dtype(X_clean["monthly_airtime_spend"])
    assert pd.api.types.is_numeric_dtype(X_clean["ussd_bank_usage"])
    assert pd.api.types.is_numeric_dtype(X_clean["has_bvn"])


def test_feature_engineer(sample_config, mock_raw_df):
    """Test FeatureEngineer derived variables and missing-optional safety."""
    cleaner = DataCleaner(sample_config)
    y = pd.Series([0, 1, 0, 1, 0])
    X_clean, _ = cleaner.clean(mock_raw_df, y)

    engineer = FeatureEngineer(sample_config)
    X_featured = engineer.engineer(X_clean)

    for col in [
        "age",
        "loan_fee_ratio",
        "is_repeat_customer",
        "days_since_creation",
        "prev_repayment_reliability",
        "loan_amount_vs_prev_avg",
        "loan_escalation_flag",
    ]:
        assert col in X_featured.columns

    for col in X_featured.columns:
        assert not pd.api.types.is_datetime64_any_dtype(X_featured[col])

    assert np.allclose(X_featured["loan_fee_ratio"], 0.15)
    assert X_featured["is_repeat_customer"].iloc[0] == 0
    assert X_featured["is_repeat_customer"].iloc[2] == 1

    # Verify fallback to prev_loan_count and safe handling of omitted Nigerian fields
    api_df = mock_raw_df.drop(columns=["loannumber"]).copy()
    api_df["prev_loan_count"] = [0, 2, 1, 0, 3]
    api_df["annual_income"] = None
    api_df["monthly_airtime_spend"] = None
    api_clean, _ = cleaner.clean(api_df, y)
    api_featured = engineer.engineer(api_clean)
    assert list(api_featured["is_repeat_customer"]) == [0, 1, 1, 0, 1]
    assert api_featured["debt_to_income_ratio"].iloc[0] == 0.0
    assert api_featured["airtime_to_income_ratio"].iloc[0] == 0.0


def test_feature_engineer_leaves_missing_age_nan(sample_config, mock_raw_df):
    """Missing birthdate must leave age as NaN for the fitted imputer."""
    df = mock_raw_df.copy()
    df.loc[0, "birthdate"] = pd.NaT
    cleaner = DataCleaner(sample_config)
    X_clean, _ = cleaner.clean(df, pd.Series([0, 1, 0, 1, 0]))
    X_featured = FeatureEngineer(sample_config).engineer(X_clean)
    assert pd.isna(X_featured["age"].iloc[0])


def test_preprocessor_int32_and_winsoriser(sample_config):
    """Preprocessor must retain int32 features and clip 1-row inference outliers."""
    rng = np.random.default_rng(42)
    n = 60
    X_train = pd.DataFrame(
        {
            "amount": rng.normal(loc=100.0, scale=10.0, size=n),
            "flag_i32": rng.integers(0, 2, size=n).astype(np.int32),
            "cat": rng.choice(["a", "b", "c"], size=n),
        }
    )
    y_train = pd.Series(rng.integers(0, 2, size=n))

    cfg = PipelineConfig(smote_k_neighbors=1)
    prep = Preprocessor(cfg)
    prep.fit_transform(X_train, y_train, use_smote=False)

    assert "flag_i32" in prep.numeric_features
    names = prep.get_feature_names()
    assert any("flag_i32" in name for name in names)

    # Transform a 1-row extreme outlier and a moderately large value above upper cap
    row_moderate = pd.DataFrame({"amount": [200.0], "flag_i32": [1], "cat": ["a"]})
    row_extreme = pd.DataFrame({"amount": [10_000.0], "flag_i32": [1], "cat": ["a"]})
    t_mod = prep.transform(row_moderate)
    t_ext = prep.transform(row_extreme)
    # Both must be clipped identically to the training-fitted upper bound
    assert np.isclose(t_mod[0, 0], t_ext[0, 0])


def test_preprocessor_serialization(sample_config, mock_raw_df):
    """Test Preprocessor transformation, SMOTE balancing, and serialization."""
    cleaner = DataCleaner(sample_config)
    y = pd.Series([0, 1, 0, 1, 0])
    X_clean, _ = cleaner.clean(mock_raw_df, y)
    X_featured = FeatureEngineer(sample_config).engineer(X_clean)

    sample_config.smote_k_neighbors = 1
    preprocessor = Preprocessor(sample_config)
    X_trans, y_res = preprocessor.fit_transform(X_featured, y)

    assert X_trans.shape[1] > X_featured.shape[1]
    unique, counts = np.unique(y_res, return_counts=True)
    class_dist = dict(zip(unique, counts))
    assert class_dist[0] == class_dist[1]

    X_test_trans = preprocessor.transform(X_featured)
    assert X_test_trans.shape == (X_featured.shape[0], X_trans.shape[1])

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_pkl_path = os.path.join(tmpdir, "preprocessor.pkl")
        preprocessor.save(temp_pkl_path)
        assert os.path.exists(temp_pkl_path)

        loaded = Preprocessor.load(temp_pkl_path, sample_config)
        assert loaded._is_fitted
        assert loaded.numeric_features == preprocessor.numeric_features


def test_model_trainer_and_cv_selection(sample_config):
    """Test ModelTrainer training, leak-free metrics, and CV-based selection."""
    trainer = ModelTrainer(sample_config, selection_metric="average_precision")

    np.random.seed(42)
    X_train = np.random.randn(100, 10)
    y_train = np.random.choice([0, 1], size=100)
    X_test = np.random.randn(20, 10)
    y_test = np.random.choice([0, 1], size=20)

    cv_results = trainer.train_all(X_train, y_train)
    assert len(cv_results) == 4
    for model_name in ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]:
        assert model_name in cv_results
        assert "roc_auc_mean" in cv_results[model_name]
        assert "pr_auc_mean" in cv_results[model_name]

    eval_results = trainer.evaluate_all(X_test, y_test)
    assert len(eval_results) == 4
    for model_name in eval_results:
        assert "auc_roc" in eval_results[model_name]
        assert "pr_auc" in eval_results[model_name]
        assert "f1" in eval_results[model_name]
        assert "confusion_matrix" in eval_results[model_name]

    best_name, best_model = trainer.get_best_model()
    expected_best = max(cv_results, key=lambda n: cv_results[n]["mean"])
    assert best_name == expected_best
    assert isinstance(best_model, LogisticRegression) or hasattr(best_model, "fit")


def test_shap_explainer_explain_and_plot():
    """Verify single-pass explain_and_plot returns full, top-5, and valid PNG."""
    rng = np.random.default_rng(7)
    n = 40
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
            "f4": rng.normal(size=n),
            "f5": rng.normal(size=n),
            "f6": rng.normal(size=n),
        }
    )
    y = pd.Series((X["f1"] + X["f2"] > 0).astype(int))

    prep = Preprocessor(PipelineConfig())
    X_trans, y_arr = prep.fit_transform(X, y, use_smote=False)
    model = LogisticRegression(random_state=42).fit(X_trans, y_arr)
    explainer = SHAPExplainer(model, prep, X_trans[:20])

    all_factors, top_factors, plot_b64 = explainer.explain_and_plot(
        X.iloc[[0]], top_n=5
    )
    assert len(all_factors) == 6
    assert len(top_factors) == 5
    assert plot_b64 is not None
    raw_png = base64.b64decode(plot_b64)
    assert raw_png.startswith(b"\x89PNG")
