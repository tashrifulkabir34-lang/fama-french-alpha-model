"""
test_data_loader.py
===================
Unit tests for the data_loader module using synthetic data (no live API calls).

Author: tashrifulkabir34-lang
"""

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.data_loader import align_returns_and_factors, train_test_split_by_date


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_factors():
    """Create synthetic Fama-French factor data."""
    np.random.seed(42)
    dates = pd.date_range("2010-01-01", periods=120, freq="MS")
    df = pd.DataFrame({
        "Mkt_RF": np.random.normal(0.007, 0.04, 120),
        "SMB": np.random.normal(0.002, 0.025, 120),
        "HML": np.random.normal(0.003, 0.025, 120),
        "RF": np.full(120, 0.0001),
    }, index=dates)
    return df


@pytest.fixture
def synthetic_fund_returns(synthetic_factors):
    """Synthetic fund returns correlated with FF3 factors."""
    np.random.seed(99)
    factors = synthetic_factors
    # Build returns: R = alpha + 1.0*Mkt + 0.3*SMB - 0.2*HML + epsilon
    alpha = 0.002
    ret = (
        alpha
        + 1.0 * factors["Mkt_RF"]
        + 0.3 * factors["SMB"]
        - 0.2 * factors["HML"]
        + factors["RF"]
        + np.random.normal(0, 0.01, 120)
    )
    return pd.DataFrame({"FUND_A": ret}, index=factors.index)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAlignReturnsAndFactors:
    def test_common_index(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        assert len(excess) == len(factors)
        assert excess.index.equals(factors.index)

    def test_excess_returns_subtract_rf(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        # Excess return should be lower than raw return by RF
        raw_aligned = synthetic_fund_returns.loc[excess.index, "FUND_A"]
        rf_aligned = factors.loc[excess.index, "RF"]
        expected = raw_aligned - rf_aligned
        pd.testing.assert_series_equal(
            excess["FUND_A"].round(10),
            expected.round(10),
            check_names=False,
        )

    def test_no_overlap_raises(self, synthetic_factors):
        future_dates = pd.date_range("2050-01-01", periods=10, freq="MS")
        bad_returns = pd.DataFrame(
            {"FUND_X": np.random.randn(10)}, index=future_dates
        )
        with pytest.raises(ValueError, match="No overlapping dates"):
            align_returns_and_factors(bad_returns, synthetic_factors)

    def test_output_shapes(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        assert excess.shape[1] == 1
        assert "Mkt_RF" in factors.columns
        assert "SMB" in factors.columns
        assert "HML" in factors.columns


class TestTrainTestSplit:
    def test_split_sizes(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        split = "2018-01-01"
        ret_train, ret_test, fac_train, fac_test = train_test_split_by_date(
            excess, factors, split
        )
        assert len(ret_train) + len(ret_test) == len(excess)
        assert len(fac_train) + len(fac_test) == len(factors)

    def test_train_end_before_test_start(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        split = "2018-01-01"
        ret_train, ret_test, fac_train, fac_test = train_test_split_by_date(
            excess, factors, split
        )
        if len(ret_train) > 0 and len(ret_test) > 0:
            assert ret_train.index[-1] < ret_test.index[0]

    def test_split_preserves_columns(self, synthetic_fund_returns, synthetic_factors):
        excess, factors = align_returns_and_factors(synthetic_fund_returns, synthetic_factors)
        ret_train, ret_test, fac_train, fac_test = train_test_split_by_date(
            excess, factors, "2018-01-01"
        )
        assert list(ret_train.columns) == list(ret_test.columns)
        assert list(fac_train.columns) == list(fac_test.columns)
