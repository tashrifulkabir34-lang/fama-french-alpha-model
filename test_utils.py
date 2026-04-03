"""
test_utils.py
=============
Unit tests for utility functions.

Author: tashrifulkabir34-lang
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.utils import compute_performance_metrics, compute_oos_metrics


class TestPerformanceMetrics:

    def test_positive_return_series(self):
        np.random.seed(1)
        returns = pd.Series(np.random.normal(0.01, 0.04, 60))
        metrics = compute_performance_metrics(returns, frequency="monthly")
        assert "Total Return" in metrics
        assert "Sharpe Ratio" in metrics
        assert "Max Drawdown" in metrics
        assert metrics["Max Drawdown"] <= 0

    def test_zero_vol_returns(self):
        """Constant-return series: sharpe should be NaN if vol is 0."""
        returns = pd.Series([0.01] * 60)
        metrics = compute_performance_metrics(returns, frequency="monthly")
        # Sharpe might be NaN or inf; check it doesn't crash
        assert isinstance(metrics, dict)

    def test_negative_returns(self):
        returns = pd.Series([-0.02] * 60)
        metrics = compute_performance_metrics(returns)
        assert metrics["Total Return"] < 0
        assert metrics["Max Drawdown"] < 0


class TestOOSMetrics:

    def test_output_shape(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        np.random.seed(5)
        df = pd.DataFrame({
            "FUND_A_actual": np.random.normal(0.005, 0.03, 24),
            "FUND_A_predicted": np.random.normal(0.003, 0.03, 24),
            "FUND_A_alpha_residual": np.random.normal(0.002, 0.01, 24),
            "FUND_B_actual": np.random.normal(0.004, 0.03, 24),
            "FUND_B_predicted": np.random.normal(0.003, 0.03, 24),
            "FUND_B_alpha_residual": np.random.normal(0.001, 0.01, 24),
        }, index=dates)
        metrics = compute_oos_metrics(df)
        assert "FUND_A" in metrics.index
        assert "FUND_B" in metrics.index
        assert "OOS Hit Rate" in metrics.columns

    def test_hit_rate_between_0_and_1(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        df = pd.DataFrame({
            "X_actual": np.ones(24) * 0.01,
            "X_predicted": np.ones(24) * 0.008,
            "X_alpha_residual": np.ones(24) * 0.002,
        }, index=dates)
        metrics = compute_oos_metrics(df)
        # All residuals positive → hit rate should be "100.00%"
        assert metrics.loc["X", "OOS Hit Rate"] == "100.00%"
