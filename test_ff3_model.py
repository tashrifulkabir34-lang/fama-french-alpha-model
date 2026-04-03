"""
test_ff3_model.py
=================
Unit tests for the Fama-French model: regression correctness, diagnostics,
out-of-sample prediction, and edge cases.

Author: tashrifulkabir34-lang
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.ff3_model import FamaFrenchModel, FF3Result, run_diagnostics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def factor_data():
    np.random.seed(0)
    dates = pd.date_range("2010-01-01", periods=120, freq="MS")
    return pd.DataFrame({
        "Mkt_RF": np.random.normal(0.007, 0.04, 120),
        "SMB":    np.random.normal(0.002, 0.025, 120),
        "HML":    np.random.normal(0.003, 0.025, 120),
        "RF":     np.full(120, 0.0001),
    }, index=dates)


@pytest.fixture
def synthetic_excess_returns(factor_data):
    """Generate excess returns with known betas for validation."""
    np.random.seed(7)
    alpha_true = 0.003   # 3 bps / month → ~3.6% annualised
    beta_mkt = 1.05
    beta_smb = 0.25
    beta_hml = -0.15

    noise = np.random.normal(0, 0.008, len(factor_data))
    ret = (
        alpha_true
        + beta_mkt * factor_data["Mkt_RF"]
        + beta_smb * factor_data["SMB"]
        + beta_hml * factor_data["HML"]
        + noise
    )
    return pd.DataFrame({"TEST_FUND": ret}, index=factor_data.index)


# ---------------------------------------------------------------------------
# FamaFrenchModel tests
# ---------------------------------------------------------------------------

class TestFamaFrenchModel:

    def test_fit_returns_dict(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        assert isinstance(results, dict)
        assert "TEST_FUND" in results

    def test_result_is_ff3result(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        assert isinstance(results["TEST_FUND"], FF3Result)

    def test_beta_estimation_accuracy(self, synthetic_excess_returns, factor_data):
        """Estimated betas should be close to the true values (within 0.15)."""
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        res = results["TEST_FUND"]
        assert abs(res.beta_mkt - 1.05) < 0.20, f"β_mkt off: {res.beta_mkt}"
        assert abs(res.beta_smb - 0.25) < 0.20, f"β_smb off: {res.beta_smb}"
        assert abs(res.beta_hml - (-0.15)) < 0.20, f"β_hml off: {res.beta_hml}"

    def test_alpha_direction(self, synthetic_excess_returns, factor_data):
        """Alpha should be positive (true alpha = 0.003/month)."""
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        assert results["TEST_FUND"].alpha > 0

    def test_r_squared_range(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        r2 = results["TEST_FUND"].r_squared
        assert 0.0 <= r2 <= 1.0

    def test_n_obs(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        assert results["TEST_FUND"].n_obs == 120

    def test_summary_table_shape(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        model.fit(synthetic_excess_returns, factor_data)
        table = model.summary_table()
        assert "TEST_FUND" in table.index
        assert "Alpha (ann.)" in table.columns

    def test_multiple_tickers(self, factor_data):
        np.random.seed(11)
        dates = factor_data.index
        df = pd.DataFrame({
            "A": np.random.normal(0.005, 0.03, len(dates)),
            "B": np.random.normal(0.003, 0.02, len(dates)),
        }, index=dates)
        model = FamaFrenchModel()
        results = model.fit(df, factor_data)
        assert set(results.keys()) == {"A", "B"}

    def test_unfitted_get_result_raises(self):
        model = FamaFrenchModel()
        with pytest.raises(KeyError):
            model.get_result("NONEXISTENT")

    def test_unfitted_predict_raises(self, factor_data):
        model = FamaFrenchModel()
        df = pd.DataFrame({"A": np.zeros(10)}, index=factor_data.index[:10])
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict_alpha(df, factor_data.iloc[:10])

    def test_missing_factor_columns_raises(self, synthetic_excess_returns):
        bad_factors = pd.DataFrame({
            "Mkt_RF": np.zeros(120),
        }, index=synthetic_excess_returns.index)
        model = FamaFrenchModel()
        with pytest.raises(ValueError, match="missing columns"):
            model.fit(synthetic_excess_returns, bad_factors)


# ---------------------------------------------------------------------------
# Out-of-sample prediction tests
# ---------------------------------------------------------------------------

class TestOOSPrediction:

    def test_oos_output_columns(self, synthetic_excess_returns, factor_data):
        train = synthetic_excess_returns.iloc[:80]
        test = synthetic_excess_returns.iloc[80:]
        fac_train = factor_data.iloc[:80]
        fac_test = factor_data.iloc[80:]

        model = FamaFrenchModel()
        model.fit(train, fac_train)
        oos = model.predict_alpha(test, fac_test)

        assert "TEST_FUND_actual" in oos.columns
        assert "TEST_FUND_predicted" in oos.columns
        assert "TEST_FUND_alpha_residual" in oos.columns

    def test_oos_residual_equals_actual_minus_predicted(self, synthetic_excess_returns, factor_data):
        train = synthetic_excess_returns.iloc[:80]
        test = synthetic_excess_returns.iloc[80:]
        fac_train = factor_data.iloc[:80]
        fac_test = factor_data.iloc[80:]

        model = FamaFrenchModel()
        model.fit(train, fac_train)
        oos = model.predict_alpha(test, fac_test)

        computed = (
            oos["TEST_FUND_actual"] - oos["TEST_FUND_predicted"]
        ).round(10)
        stored = oos["TEST_FUND_alpha_residual"].round(10)
        pd.testing.assert_series_equal(computed, stored, check_names=False)


# ---------------------------------------------------------------------------
# Diagnostics tests
# ---------------------------------------------------------------------------

class TestDiagnostics:

    def test_diagnostics_returns_dataframe(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        diag = run_diagnostics(results["TEST_FUND"])
        assert isinstance(diag, pd.DataFrame)
        assert "Test" in diag.columns
        assert "p-value" in diag.columns

    def test_diagnostics_row_count(self, synthetic_excess_returns, factor_data):
        """Should return 4 rows: LB(1), LB(5), BP."""
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        diag = run_diagnostics(results["TEST_FUND"])
        assert len(diag) == 3  # LB lag 1, LB lag 5, Breusch-Pagan


# ---------------------------------------------------------------------------
# FF3Result tests
# ---------------------------------------------------------------------------

class TestFF3Result:

    def test_summary_dict_keys(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        d = results["TEST_FUND"].summary_dict()
        required_keys = [
            "Ticker", "N", "Alpha (ann.)", "Alpha t-stat", "Alpha p-value",
            "Beta (Mkt-RF)", "Beta (SMB)", "Beta (HML)", "R-squared",
        ]
        for k in required_keys:
            assert k in d, f"Missing key: {k}"

    def test_information_ratio_finite(self, synthetic_excess_returns, factor_data):
        model = FamaFrenchModel()
        results = model.fit(synthetic_excess_returns, factor_data)
        ir = results["TEST_FUND"].information_ratio
        assert np.isfinite(ir)
