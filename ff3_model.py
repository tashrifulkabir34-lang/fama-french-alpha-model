"""
ff3_model.py
============
Fama-French Three-Factor OLS regression with Newey-West HAC standard errors.

Estimates:
    R_i - R_f = alpha + beta_mkt*(Mkt-RF) + beta_smb*SMB + beta_hml*HML + epsilon

Reference: Fama & French (1993), "Common risk factors in the returns on stocks
and bonds", Journal of Financial Economics.

Author: tashrifulkabir34-lang
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
try:
    from statsmodels.regression.linear_model import RegressionResultsWrapper
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
except ImportError:
    RegressionResultsWrapper = object  # fallback for type hints only

logger = logging.getLogger(__name__)

FACTOR_COLS = ["Mkt_RF", "SMB", "HML"]


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------

@dataclass
class FF3Result:
    """Container for Fama-French regression results."""

    ticker: str
    n_obs: int
    alpha: float
    alpha_tstat: float
    alpha_pval: float
    alpha_significant: bool
    beta_mkt: float
    beta_smb: float
    beta_hml: float
    r_squared: float
    adj_r_squared: float
    information_ratio: float
    residual_std: float
    factor_loadings: Dict[str, float] = field(default_factory=dict)
    factor_tvals: Dict[str, float] = field(default_factory=dict)
    factor_pvals: Dict[str, float] = field(default_factory=dict)
    factor_conf_int: Optional[pd.DataFrame] = None
    fitted_values: Optional[pd.Series] = None
    residuals: Optional[pd.Series] = None
    raw_result: Optional[RegressionResultsWrapper] = None

    def summary_dict(self) -> dict:
        """Return a flat dictionary of key statistics."""
        return {
            "Ticker": self.ticker,
            "N": self.n_obs,
            "Alpha (ann.)": self.alpha * 12,
            "Alpha t-stat": self.alpha_tstat,
            "Alpha p-value": self.alpha_pval,
            "Alpha significant (5%)": self.alpha_significant,
            "Beta (Mkt-RF)": self.beta_mkt,
            "Beta (SMB)": self.beta_smb,
            "Beta (HML)": self.beta_hml,
            "R-squared": self.r_squared,
            "Adj. R-squared": self.adj_r_squared,
            "Information Ratio": self.information_ratio,
            "Residual Std": self.residual_std,
        }


# ---------------------------------------------------------------------------
# Core Model
# ---------------------------------------------------------------------------

class FamaFrenchModel:
    """
    Fama-French Three-Factor Model estimator.

    Uses OLS with Newey-West HAC covariance matrix to account for potential
    autocorrelation and heteroskedasticity in return residuals.

    Parameters
    ----------
    n_lags : int
        Number of lags for Newey-West HAC estimator (default: 6 for monthly data).
    alpha_level : float
        Significance level for alpha hypothesis test (default: 0.05).
    """

    def __init__(self, n_lags: int = 6, alpha_level: float = 0.05):
        self.n_lags = n_lags
        self.alpha_level = alpha_level
        self._results: Dict[str, FF3Result] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        excess_returns: pd.DataFrame,
        factors: pd.DataFrame,
    ) -> Dict[str, FF3Result]:
        """
        Fit the FF3 model for each column in excess_returns.

        Parameters
        ----------
        excess_returns : pd.DataFrame
            Fund excess returns (R - Rf), columns = ticker names.
        factors : pd.DataFrame
            Factor data with columns including 'Mkt_RF', 'SMB', 'HML'.

        Returns
        -------
        Dict mapping ticker -> FF3Result
        """
        X = self._build_factor_matrix(factors)

        for ticker in excess_returns.columns:
            y = excess_returns[ticker].dropna()
            X_aligned = X.loc[y.index]

            logger.info("Fitting FF3 model for %s (%d obs)", ticker, len(y))
            result = self._fit_single(ticker, y, X_aligned)
            self._results[ticker] = result

        return self._results

    def predict_alpha(
        self,
        excess_returns: pd.DataFrame,
        factors: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Given fitted model, predict out-of-sample residuals (realized alpha proxy).

        Parameters
        ----------
        excess_returns : pd.DataFrame
            Out-of-sample excess returns.
        factors : pd.DataFrame
            Out-of-sample factor data.

        Returns
        -------
        pd.DataFrame with columns [ticker + '_predicted', ticker + '_residual']
        """
        if not self._results:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

        X_oos = self._build_factor_matrix(factors)
        output_frames = []

        for ticker, res in self._results.items():
            if ticker not in excess_returns.columns:
                continue

            y_oos = excess_returns[ticker].dropna()
            X_oos_aligned = X_oos.loc[y_oos.index]

            params = res.raw_result.params
            y_hat = X_oos_aligned @ params

            residuals = y_oos - y_hat
            df = pd.DataFrame({
                f"{ticker}_actual": y_oos,
                f"{ticker}_predicted": y_hat,
                f"{ticker}_alpha_residual": residuals,
            })
            output_frames.append(df)

        return pd.concat(output_frames, axis=1)

    def summary_table(self) -> pd.DataFrame:
        """Return a summary DataFrame of all fitted tickers."""
        rows = [r.summary_dict() for r in self._results.values()]
        return pd.DataFrame(rows).set_index("Ticker")

    def get_result(self, ticker: str) -> FF3Result:
        """Retrieve FF3Result for a specific ticker."""
        if ticker not in self._results:
            raise KeyError(f"No fitted result for '{ticker}'.")
        return self._results[ticker]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_factor_matrix(self, factors: pd.DataFrame) -> pd.DataFrame:
        """Add constant and select factor columns."""
        missing = [c for c in FACTOR_COLS if c not in factors.columns]
        if missing:
            raise ValueError(f"Factor DataFrame missing columns: {missing}")

        X = factors[FACTOR_COLS].copy()
        X = sm.add_constant(X)
        return X

    def _fit_single(
        self,
        ticker: str,
        y: pd.Series,
        X: pd.DataFrame,
    ) -> FF3Result:
        """Fit OLS with Newey-West HAC for a single return series."""
        model = sm.OLS(y, X, missing="drop")
        result = model.fit(cov_type="HAC", cov_kwds={"maxlags": self.n_lags})

        params = result.params
        tvalues = result.tvalues
        pvalues = result.pvalues
        conf_int = result.conf_int()

        alpha_val = params["const"]
        alpha_t = tvalues["const"]
        alpha_p = pvalues["const"]

        residual_std = result.resid.std()
        # Information ratio: annualised alpha / annualised residual std
        ir = (alpha_val * 12) / (residual_std * np.sqrt(12)) if residual_std > 0 else np.nan

        return FF3Result(
            ticker=ticker,
            n_obs=int(result.nobs),
            alpha=alpha_val,
            alpha_tstat=alpha_t,
            alpha_pval=alpha_p,
            alpha_significant=(alpha_p < self.alpha_level),
            beta_mkt=params.get("Mkt_RF", np.nan),
            beta_smb=params.get("SMB", np.nan),
            beta_hml=params.get("HML", np.nan),
            r_squared=result.rsquared,
            adj_r_squared=result.rsquared_adj,
            information_ratio=ir,
            residual_std=residual_std,
            factor_loadings={c: params[c] for c in FACTOR_COLS},
            factor_tvals={c: tvalues[c] for c in FACTOR_COLS},
            factor_pvals={c: pvalues[c] for c in FACTOR_COLS},
            factor_conf_int=conf_int,
            fitted_values=result.fittedvalues,
            residuals=result.resid,
            raw_result=result,
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def run_diagnostics(result: FF3Result) -> pd.DataFrame:
    """
    Run regression diagnostics on fitted residuals.

    Tests
    -----
    - Ljung-Box test for serial autocorrelation in residuals
    - Breusch-Pagan test for heteroskedasticity

    Returns
    -------
    pd.DataFrame with diagnostic results.
    """
    rows = []
    resid = result.residuals

    # Ljung-Box autocorrelation test (lag 1 and lag 5)
    lb = acorr_ljungbox(resid, lags=[1, 5], return_df=True)
    for lag, row in lb.iterrows():
        rows.append({
            "Test": f"Ljung-Box (lag {lag})",
            "Statistic": round(row["lb_stat"], 4),
            "p-value": round(row["lb_pvalue"], 4),
            "Reject H0 at 5%": row["lb_pvalue"] < 0.05,
        })

    # Breusch-Pagan heteroskedasticity test
    X = result.raw_result.model.exog
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, X)
    rows.append({
        "Test": "Breusch-Pagan (heteroskedasticity)",
        "Statistic": round(bp_stat, 4),
        "p-value": round(bp_p, 4),
        "Reject H0 at 5%": bp_p < 0.05,
    })

    return pd.DataFrame(rows)
