"""
run_analysis.py
===============
Main entry point for the Fama-French Three-Factor Alpha Model.

Usage
-----
    python run_analysis.py

Or with custom configuration:
    python run_analysis.py --tickers SPY QQQ IWM --start 2010-01-01 --split 2020-01-01

Author: tashrifulkabir34-lang
GitHub: https://github.com/tashrifulkabir34-lang/fama-french-alpha-model
"""

import argparse
import logging
import sys
import os

# Make src importable regardless of working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.data import (
    download_ff3_factors,
    download_fund_returns,
    align_returns_and_factors,
    train_test_split_by_date,
)
from src.models import FamaFrenchModel, run_diagnostics
from src.visualization import (
    print_regression_table,
    generate_dashboard,
)
from src.utils import (
    setup_logging,
    export_results_csv,
    export_oos_csv,
    compute_oos_metrics,
    generate_markdown_report,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default Configuration
# ---------------------------------------------------------------------------

DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "AGG"]
DEFAULT_START = "2005-01-01"
DEFAULT_SPLIT = "2020-01-01"
DEFAULT_END = None          # None = today
DEFAULT_FREQUENCY = "monthly"
OUTPUT_DIR = "results"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    tickers: list,
    start: str,
    split: str,
    end=None,
    frequency: str = "monthly",
    output_dir: str = OUTPUT_DIR,
) -> None:
    """Execute the full Fama-French analysis pipeline."""

    logger.info("=" * 65)
    logger.info("  FAMA-FRENCH THREE-FACTOR ALPHA MODEL")
    logger.info("  GitHub: tashrifulkabir34-lang")
    logger.info("=" * 65)

    # ---------------------------------------------------------------
    # 1. Download Data
    # ---------------------------------------------------------------
    logger.info("STEP 1/6 | Downloading Fama-French factors (%s)...", frequency)
    ff_factors = download_ff3_factors(start=start, end=end, frequency=frequency)

    logger.info("STEP 2/6 | Downloading fund return data for: %s", tickers)
    fund_returns = download_fund_returns(tickers, start=start, end=end, frequency=frequency)

    # ---------------------------------------------------------------
    # 2. Align & Compute Excess Returns
    # ---------------------------------------------------------------
    logger.info("STEP 3/6 | Aligning data and computing excess returns...")
    excess_returns, factors_aligned = align_returns_and_factors(fund_returns, ff_factors)

    # ---------------------------------------------------------------
    # 3. Train/Test Split
    # ---------------------------------------------------------------
    ret_train, ret_test, fac_train, fac_test = train_test_split_by_date(
        excess_returns, factors_aligned, split_date=split
    )

    # ---------------------------------------------------------------
    # 4. Fit In-Sample Model (with HAC)
    # ---------------------------------------------------------------
    logger.info("STEP 4/6 | Fitting FF3 OLS model with Newey-West HAC errors (in-sample)...")
    model = FamaFrenchModel(n_lags=6, alpha_level=0.05)
    is_results = model.fit(ret_train, fac_train)

    # Print regression table
    print("\n" + "=" * 65)
    print("  IN-SAMPLE REGRESSION RESULTS")
    print("=" * 65)
    reg_table = print_regression_table(is_results)
    print(reg_table.to_string())
    print()

    # Diagnostics
    print("=" * 65)
    print("  REGRESSION DIAGNOSTICS")
    print("=" * 65)
    for ticker, res in is_results.items():
        print(f"\n  [{ticker}]")
        diag = run_diagnostics(res)
        print(diag.to_string(index=False))

    # ---------------------------------------------------------------
    # 5. Out-of-Sample Prediction
    # ---------------------------------------------------------------
    logger.info("STEP 5/6 | Computing out-of-sample predictions...")
    oos_preds = model.predict_alpha(ret_test, fac_test)

    oos_metrics = compute_oos_metrics(oos_preds)
    print("\n" + "=" * 65)
    print("  OUT-OF-SAMPLE PERFORMANCE METRICS")
    print("=" * 65)
    print(oos_metrics.to_string())

    # ---------------------------------------------------------------
    # 6. Generate Dashboard & Export
    # ---------------------------------------------------------------
    logger.info("STEP 6/6 | Generating dashboard charts and exporting results...")

    generate_dashboard(
        results=is_results,
        excess_returns=ret_train,
        factors=fac_train,
        oos_predictions=oos_preds,
        output_dir=output_dir,
    )

    export_results_csv(is_results, output_path=os.path.join(output_dir, "regression_results.csv"))
    export_oos_csv(oos_preds, output_path=os.path.join(output_dir, "oos_predictions.csv"))
    generate_markdown_report(
        is_results,
        oos_metrics,
        output_path=os.path.join(output_dir, "report.md"),
    )

    logger.info("Pipeline complete. All outputs saved to: %s/", output_dir)
    logger.info("=" * 65)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fama-French Three-Factor Alpha Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tickers", nargs="+", default=DEFAULT_TICKERS,
        help="List of Yahoo Finance ticker symbols to analyse.",
    )
    parser.add_argument(
        "--start", default=DEFAULT_START,
        help="Start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--split", default=DEFAULT_SPLIT,
        help="Train/test split date (YYYY-MM-DD). Data before this is in-sample.",
    )
    parser.add_argument(
        "--end", default=DEFAULT_END,
        help="End date (YYYY-MM-DD). Defaults to today.",
    )
    parser.add_argument(
        "--frequency", choices=["monthly", "daily"], default=DEFAULT_FREQUENCY,
        help="Return frequency.",
    )
    parser.add_argument(
        "--output-dir", default=OUTPUT_DIR,
        help="Directory for output charts and CSVs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging(level=logging.INFO)
    args = parse_args()
    run_pipeline(
        tickers=args.tickers,
        start=args.start,
        split=args.split,
        end=args.end,
        frequency=args.frequency,
        output_dir=args.output_dir,
    )
