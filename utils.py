"""
utils.py
========
Utility functions: logging setup, result export, performance metrics,
and report generation.

Author: tashrifulkabir34-lang
"""

import logging
import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from ..models.ff3_model import FF3Result
except ImportError:
    pass  # FF3Result imported lazily via type hints only


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a standard format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_results_csv(
    results: Dict[str, any],
    output_path: str = "results/regression_results.csv",
) -> None:
    """Export regression summary table to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rows = [r.summary_dict() for r in results.values()]
    df = pd.DataFrame(rows).set_index("Ticker")
    df.to_csv(output_path)
    logging.getLogger(__name__).info("Results exported to: %s", output_path)


def export_oos_csv(
    oos_df: pd.DataFrame,
    output_path: str = "results/oos_predictions.csv",
) -> None:
    """Export out-of-sample predictions to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    oos_df.to_csv(output_path)
    logging.getLogger(__name__).info("OOS predictions exported to: %s", output_path)


# ---------------------------------------------------------------------------
# Performance Metrics
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    returns: pd.Series,
    frequency: str = "monthly",
) -> Dict[str, float]:
    """
    Compute key performance metrics for a return series.

    Parameters
    ----------
    returns : pd.Series
    frequency : str  'monthly' or 'daily'

    Returns
    -------
    Dict of metrics.
    """
    ann_factor = 12 if frequency == "monthly" else 252
    total_return = (1 + returns).prod() - 1
    ann_return = (1 + total_return) ** (ann_factor / len(returns)) - 1
    ann_vol = returns.std() * np.sqrt(ann_factor)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Max drawdown
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()

    # Calmar
    calmar = ann_return / abs(max_dd) if max_dd != 0 else np.nan

    # Skewness and kurtosis
    skew = returns.skew()
    kurt = returns.kurt()

    return {
        "Total Return": total_return,
        "Annualised Return": ann_return,
        "Annualised Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "Skewness": skew,
        "Excess Kurtosis": kurt,
    }


def compute_oos_metrics(oos_predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute out-of-sample evaluation metrics per ticker.

    Metrics: Hit Rate, Mean Alpha Residual (ann.), OOS Sharpe of alpha residual.
    """
    residual_cols = [c for c in oos_predictions.columns if c.endswith("_alpha_residual")]
    rows = []

    for col in residual_cols:
        ticker = col.replace("_alpha_residual", "")
        resid = oos_predictions[col].dropna()

        hit_rate = (resid > 0).mean()
        mean_alpha_ann = resid.mean() * 12 * 100
        alpha_vol_ann = resid.std() * np.sqrt(12) * 100
        oos_ir = mean_alpha_ann / alpha_vol_ann if alpha_vol_ann > 0 else np.nan
        cum_alpha = ((1 + resid).prod() - 1) * 100

        rows.append({
            "Ticker": ticker,
            "OOS Hit Rate": f"{hit_rate:.2%}",
            "Mean Ann. Alpha (%)": f"{mean_alpha_ann:.4f}",
            "Ann. Alpha Vol (%)": f"{alpha_vol_ann:.4f}",
            "OOS Info. Ratio": f"{oos_ir:.4f}",
            "Cumulative OOS Alpha (%)": f"{cum_alpha:.4f}",
        })

    return pd.DataFrame(rows).set_index("Ticker")


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def generate_markdown_report(
    results: Dict[str, any],
    oos_metrics: Optional[pd.DataFrame],
    output_path: str = "results/report.md",
) -> None:
    """Generate a Markdown summary report of the analysis."""
    lines = [
        "# Fama-French Three-Factor Alpha Model — Results Report\n",
        "---\n",
        "## In-Sample Regression Results\n",
        "| Ticker | α (ann.) | t(α) | p(α) | β_mkt | β_smb | β_hml | Adj-R² | IR |",
        "|--------|----------|------|------|-------|-------|-------|--------|-----|",
    ]

    for ticker, res in results.items():
        sig = "✓" if res.alpha_significant else "✗"
        lines.append(
            f"| {ticker} | {res.alpha*1200:.4f}% {sig} | "
            f"{res.alpha_tstat:.3f} | {res.alpha_pval:.4f} | "
            f"{res.beta_mkt:.4f} | {res.beta_smb:.4f} | {res.beta_hml:.4f} | "
            f"{res.adj_r_squared:.4f} | {res.information_ratio:.4f} |"
        )

    lines.append("\n*α values are annualised. ✓ = significant at 5% level (HAC t-stat).*\n")

    if oos_metrics is not None:
        lines.append("## Out-of-Sample Performance\n")
        lines.append(oos_metrics.to_markdown())
        lines.append("")

    lines.append("\n---")
    lines.append("*Generated by Fama-French Alpha Model | github.com/tashrifulkabir34-lang*")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    logging.getLogger(__name__).info("Markdown report saved: %s", output_path)
