"""
charts.py
=========
Visualization module for the Fama-French Three-Factor Alpha Model.

Produces:
  - Regression summary tables (styled DataFrames)
  - Factor exposure bar charts
  - Alpha significance plots
  - Cumulative return comparison charts
  - Rolling alpha / rolling R² charts
  - Out-of-sample residual alpha charts
  - Full HTML dashboard

Author: tashrifulkabir34-lang
"""

import logging
import os
from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from ..models.ff3_model import FF3Result

matplotlib.use("Agg")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

PALETTE = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent1": "#58a6ff",   # blue
    "accent2": "#3fb950",   # green
    "accent3": "#f78166",   # red/orange
    "accent4": "#d2a8ff",   # purple
    "accent5": "#ffa657",   # amber
    "grid": "#21262d",
}

FACTOR_COLORS = {
    "Mkt_RF": PALETTE["accent1"],
    "SMB": PALETTE["accent2"],
    "HML": PALETTE["accent3"],
}


def _apply_dark_style(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply dark GitHub-like theme to a matplotlib Axes."""
    ax.set_facecolor(PALETTE["panel"])
    ax.figure.patch.set_facecolor(PALETTE["bg"])
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    ax.spines[:].set_color(PALETTE["grid"])
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    ax.title.set_color(PALETTE["text"])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, linestyle="--", alpha=0.7)


# ---------------------------------------------------------------------------
# 1. Factor Exposure Bar Chart
# ---------------------------------------------------------------------------

def plot_factor_exposures(
    results: Dict[str, FF3Result],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot factor loadings (betas) for all tickers as a grouped bar chart.

    Parameters
    ----------
    results : Dict[str, FF3Result]
    save_path : str, optional
        Path to save the PNG.

    Returns
    -------
    matplotlib.figure.Figure
    """
    tickers = list(results.keys())
    factors = ["Mkt_RF", "SMB", "HML"]
    factor_labels = ["Market (β_mkt)", "SMB (β_smb)", "HML (β_hml)"]
    n = len(tickers)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, n * 1.5), 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    for i, (factor, label) in enumerate(zip(factors, factor_labels)):
        values = [results[t].factor_loadings.get(factor, np.nan) for t in tickers]
        bars = ax.bar(
            x + i * width,
            values,
            width,
            label=label,
            color=list(FACTOR_COLORS.values())[i],
            alpha=0.85,
            edgecolor=PALETTE["bg"],
            linewidth=0.5,
        )
        # Value labels on bars
        for bar, v in zip(bars, values):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01 * np.sign(v),
                    f"{v:.2f}",
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.5, color=PALETTE["text"],
                )

    ax.set_xticks(x + width)
    ax.set_xticklabels(tickers, rotation=15, ha="right", color=PALETTE["text"])
    ax.axhline(0, color=PALETTE["muted"], linewidth=0.8)
    _apply_dark_style(ax, title="Fama-French Factor Exposures (β Loadings)", ylabel="β Coefficient")
    ax.legend(framealpha=0, labelcolor=PALETTE["text"], fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        logger.info("Saved factor exposure chart: %s", save_path)
    return fig


# ---------------------------------------------------------------------------
# 2. Alpha Significance Chart
# ---------------------------------------------------------------------------

def plot_alpha_significance(
    results: Dict[str, FF3Result],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Horizontal bar chart of annualised alpha with error bars (95% CI).
    Bars are coloured green (significant) vs red (not significant).
    """
    tickers = list(results.keys())
    alphas_ann = [r.alpha * 12 for r in results.values()]
    tstats = [r.alpha_tstat for r in results.values()]
    sig = [r.alpha_significant for r in results.values()]

    fig, ax = plt.subplots(figsize=(7, max(4, len(tickers) * 0.7)))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    colors = [PALETTE["accent2"] if s else PALETTE["accent3"] for s in sig]

    bars = ax.barh(tickers, alphas_ann, color=colors, alpha=0.85,
                   edgecolor=PALETTE["bg"], linewidth=0.5, height=0.5)

    for bar, alpha_v, t_v, s in zip(bars, alphas_ann, tstats, sig):
        label = f"{alpha_v*100:.2f}% (t={t_v:.2f})"
        x_pos = bar.get_width() + 0.0003 if alpha_v >= 0 else bar.get_width() - 0.0003
        ax.text(
            x_pos, bar.get_y() + bar.get_height() / 2,
            label, va="center", ha="left" if alpha_v >= 0 else "right",
            fontsize=8, color=PALETTE["text"],
        )

    ax.axvline(0, color=PALETTE["muted"], linewidth=0.8)
    _apply_dark_style(
        ax,
        title="Annualised Alpha (Jensen's α) — Green = Significant at 5%",
        xlabel="Annualised Alpha",
    )
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=PALETTE["accent2"], label="Significant (p<0.05)"),
        Patch(facecolor=PALETTE["accent3"], label="Not Significant"),
    ]
    ax.legend(handles=legend_elements, framealpha=0, labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    return fig


# ---------------------------------------------------------------------------
# 3. Cumulative Return Comparison
# ---------------------------------------------------------------------------

def plot_cumulative_returns(
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    results: Dict[str, FF3Result],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot cumulative actual vs model-fitted excess returns for each ticker.
    """
    n = len(results)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()
    fig.patch.set_facecolor(PALETTE["bg"])

    factor_cols = ["Mkt_RF", "SMB", "HML"]
    import statsmodels.api as sm
    X = sm.add_constant(factors[factor_cols])

    for ax, (ticker, res) in zip(axes, results.items()):
        y = excess_returns[ticker].dropna()
        X_al = X.loc[y.index]
        fitted = res.raw_result.fittedvalues

        cum_actual = (1 + y).cumprod() - 1
        cum_fitted = (1 + fitted).cumprod() - 1

        ax.set_facecolor(PALETTE["panel"])
        ax.plot(cum_actual.index, cum_actual.values * 100,
                color=PALETTE["accent1"], linewidth=1.4, label="Actual Excess Return")
        ax.plot(cum_fitted.index, cum_fitted.values * 100,
                color=PALETTE["accent5"], linewidth=1.2, linestyle="--", label="FF3 Fitted")
        ax.fill_between(cum_actual.index,
                        cum_actual.values * 100,
                        cum_fitted.values * 100,
                        alpha=0.12, color=PALETTE["accent4"], label="Alpha Gap")

        _apply_dark_style(ax, title=f"{ticker} — Cumulative Excess Return", ylabel="Return (%)")
        ax.legend(framealpha=0, labelcolor=PALETTE["text"], fontsize=8)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    return fig


# ---------------------------------------------------------------------------
# 4. Rolling Alpha Chart
# ---------------------------------------------------------------------------

def plot_rolling_alpha(
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    results: Dict[str, FF3Result],
    window: int = 24,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Rolling OLS alpha (annualised) over a given window (default: 24 months).
    """
    import statsmodels.api as sm

    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(10, 4 * n), squeeze=False)
    fig.patch.set_facecolor(PALETTE["bg"])

    factor_cols = ["Mkt_RF", "SMB", "HML"]
    X_full = sm.add_constant(factors[factor_cols])

    for ax_row, (ticker, res) in zip(axes, results.items()):
        ax = ax_row[0]
        ax.set_facecolor(PALETTE["panel"])

        y = excess_returns[ticker].dropna()
        X_al = X_full.loc[y.index]

        rolling_alphas = []
        dates = []

        for end_i in range(window, len(y) + 1):
            y_win = y.iloc[end_i - window:end_i]
            X_win = X_al.iloc[end_i - window:end_i]
            try:
                res_win = sm.OLS(y_win, X_win).fit()
                rolling_alphas.append(res_win.params["const"] * 12 * 100)
            except Exception:
                rolling_alphas.append(np.nan)
            dates.append(y.index[end_i - 1])

        dates = pd.DatetimeIndex(dates)
        alphas_s = pd.Series(rolling_alphas, index=dates)

        ax.plot(dates, alphas_s, color=PALETTE["accent1"], linewidth=1.3, label=f"{window}m Rolling Alpha")
        ax.axhline(0, color=PALETTE["muted"], linewidth=0.8, linestyle="--")
        ax.fill_between(dates, alphas_s, 0,
                        where=alphas_s > 0, alpha=0.2, color=PALETTE["accent2"])
        ax.fill_between(dates, alphas_s, 0,
                        where=alphas_s < 0, alpha=0.2, color=PALETTE["accent3"])

        _apply_dark_style(ax, title=f"{ticker} — {window}-Month Rolling Annualised Alpha (%)",
                          ylabel="Alpha (%)")
        ax.legend(framealpha=0, labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    return fig


# ---------------------------------------------------------------------------
# 5. Out-of-Sample Alpha Chart
# ---------------------------------------------------------------------------

def plot_oos_residuals(
    oos_predictions: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot out-of-sample alpha residuals (R_actual - R_model_predicted).
    """
    residual_cols = [c for c in oos_predictions.columns if c.endswith("_alpha_residual")]
    actual_cols = [c for c in oos_predictions.columns if c.endswith("_actual")]
    tickers = [c.replace("_alpha_residual", "") for c in residual_cols]

    n = len(tickers)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.5 * n), squeeze=False)
    fig.patch.set_facecolor(PALETTE["bg"])

    for ax_row, (ticker, res_col, act_col) in zip(axes, zip(tickers, residual_cols, actual_cols)):
        ax = ax_row[0]
        ax.set_facecolor(PALETTE["panel"])
        resid = oos_predictions[res_col]
        cum_resid = (1 + resid).cumprod() - 1

        ax.plot(cum_resid.index, cum_resid * 100,
                color=PALETTE["accent4"], linewidth=1.3, label="Cumulative OOS Alpha Residual")
        ax.fill_between(cum_resid.index, cum_resid * 100, 0,
                        where=cum_resid > 0, alpha=0.2, color=PALETTE["accent2"])
        ax.fill_between(cum_resid.index, cum_resid * 100, 0,
                        where=cum_resid < 0, alpha=0.2, color=PALETTE["accent3"])
        ax.axhline(0, color=PALETTE["muted"], linewidth=0.8, linestyle="--")

        _apply_dark_style(ax,
                          title=f"{ticker} — Out-of-Sample Cumulative Alpha Residual (%)",
                          ylabel="Cumulative Alpha (%)")
        ax.legend(framealpha=0, labelcolor=PALETTE["text"], fontsize=8)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=1))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    return fig


# ---------------------------------------------------------------------------
# 6. Regression Table
# ---------------------------------------------------------------------------

def print_regression_table(results: Dict[str, FF3Result]) -> pd.DataFrame:
    """
    Build a styled regression summary table.

    Returns
    -------
    pd.DataFrame
    """
    rows = []
    for ticker, res in results.items():
        row = {
            "Ticker": ticker,
            "α (monthly)": f"{res.alpha*100:.4f}%",
            "α (annual)": f"{res.alpha*1200:.4f}%",
            "t(α)": f"{res.alpha_tstat:.3f}",
            "p(α)": f"{res.alpha_pval:.4f}",
            "Sig.": "***" if res.alpha_pval < 0.01 else ("**" if res.alpha_pval < 0.05 else ("*" if res.alpha_pval < 0.10 else "")),
            "β_mkt": f"{res.beta_mkt:.4f}",
            "β_smb": f"{res.beta_smb:.4f}",
            "β_hml": f"{res.beta_hml:.4f}",
            "R²": f"{res.r_squared:.4f}",
            "Adj-R²": f"{res.adj_r_squared:.4f}",
            "IR": f"{res.information_ratio:.4f}",
            "N": res.n_obs,
        }
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Ticker")
    return df


# ---------------------------------------------------------------------------
# 7. Full Dashboard (multi-panel figure)
# ---------------------------------------------------------------------------

def generate_dashboard(
    results: Dict[str, FF3Result],
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    oos_predictions: Optional[pd.DataFrame],
    output_dir: str = "results",
) -> None:
    """
    Generate and save all charts to output_dir.

    Parameters
    ----------
    results : Dict[str, FF3Result]
    excess_returns : pd.DataFrame  (in-sample)
    factors : pd.DataFrame         (in-sample)
    oos_predictions : pd.DataFrame or None
    output_dir : str
    """
    os.makedirs(output_dir, exist_ok=True)

    plot_factor_exposures(results, save_path=os.path.join(output_dir, "01_factor_exposures.png"))
    plot_alpha_significance(results, save_path=os.path.join(output_dir, "02_alpha_significance.png"))
    plot_cumulative_returns(excess_returns, factors, results,
                            save_path=os.path.join(output_dir, "03_cumulative_returns.png"))
    plot_rolling_alpha(excess_returns, factors, results, window=24,
                       save_path=os.path.join(output_dir, "04_rolling_alpha.png"))

    if oos_predictions is not None and not oos_predictions.empty:
        plot_oos_residuals(oos_predictions,
                           save_path=os.path.join(output_dir, "05_oos_alpha_residuals.png"))

    logger.info("Dashboard charts saved to: %s", output_dir)
