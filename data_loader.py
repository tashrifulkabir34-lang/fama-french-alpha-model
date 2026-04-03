"""
data_loader.py
==============
Downloads and preprocesses Fama-French three-factor data from Kenneth French's
Data Library via pandas-datareader and fetches fund/portfolio return data via yfinance.

Author: tashrifulkabir34-lang
"""

import logging
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import yfinance as yf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FF3_DATASET = "F-F_Research_Data_Factors"  # Kenneth French library key
FAMAFRENCH_SOURCE = "famafrench"


# ---------------------------------------------------------------------------
# Fama-French Factor Data
# ---------------------------------------------------------------------------

def download_ff3_factors(
    start: str = "2000-01-01",
    end: Optional[str] = None,
    frequency: str = "monthly",
) -> pd.DataFrame:
    """
    Download Fama-French three-factor data from Kenneth French's Data Library.

    Parameters
    ----------
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date in 'YYYY-MM-DD' format. Defaults to today.
    frequency : str
        'monthly' (default) or 'daily'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['Mkt-RF', 'SMB', 'HML', 'RF'] in decimal form.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    dataset_key = FF3_DATASET if frequency == "monthly" else "F-F_Research_Data_Factors_daily"

    logger.info("Downloading Fama-French factors (%s) from %s to %s", frequency, start, end)

    try:
        raw = web.DataReader(dataset_key, FAMAFRENCH_SOURCE, start=start, end=end)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download Fama-French data. Check network and package versions.\n{exc}"
        ) from exc

    # pandas-datareader returns a dict; index 0 is the factors table
    factors: pd.DataFrame = raw[0].copy()

    # Convert from percentage to decimal
    factors = factors / 100.0

    # Ensure datetime index
    if frequency == "monthly":
        factors.index = pd.to_datetime(factors.index.to_timestamp())
    else:
        factors.index = pd.to_datetime(factors.index)

    # Rename to standard names if needed
    factors.rename(columns={"Mkt-RF": "Mkt_RF"}, inplace=True)

    factors = factors.loc[start:end]
    logger.info("Downloaded %d %s factor observations.", len(factors), frequency)
    return factors


# ---------------------------------------------------------------------------
# Fund / Portfolio Return Data
# ---------------------------------------------------------------------------

def download_fund_returns(
    tickers: list,
    start: str = "2000-01-01",
    end: Optional[str] = None,
    frequency: str = "monthly",
) -> pd.DataFrame:
    """
    Download adjusted closing prices and compute returns for given tickers.

    Parameters
    ----------
    tickers : list of str
        List of Yahoo Finance ticker symbols (ETFs, mutual funds, stocks).
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date. Defaults to today.
    frequency : str
        'monthly' or 'daily'.

    Returns
    -------
    pd.DataFrame
        DataFrame of simple returns (columns = tickers).
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    logger.info("Downloading price data for: %s", tickers)

    interval = "1mo" if frequency == "monthly" else "1d"
    raw = yf.download(tickers, start=start, end=end, interval=interval,
                      auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    # Drop columns with all NaN
    prices.dropna(axis=1, how="all", inplace=True)

    returns = prices.pct_change().dropna()
    logger.info("Computed returns shape: %s", returns.shape)
    return returns


# ---------------------------------------------------------------------------
# Data Alignment Utility
# ---------------------------------------------------------------------------

def align_returns_and_factors(
    fund_returns: pd.DataFrame,
    ff_factors: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align fund returns and Fama-French factors on a common date index.

    Parameters
    ----------
    fund_returns : pd.DataFrame
        Fund return series.
    ff_factors : pd.DataFrame
        Fama-French factor data including risk-free rate 'RF'.

    Returns
    -------
    Tuple of (aligned fund excess returns, aligned factor DataFrame)
    """
    # Align on common dates
    common_idx = fund_returns.index.intersection(ff_factors.index)

    if len(common_idx) == 0:
        raise ValueError(
            "No overlapping dates between fund returns and factor data. "
            "Check frequency alignment (monthly vs daily)."
        )

    fund_aligned = fund_returns.loc[common_idx].copy()
    factors_aligned = ff_factors.loc[common_idx].copy()

    rf = factors_aligned["RF"]

    # Compute excess returns: R_fund - R_f
    excess_returns = fund_aligned.subtract(rf, axis=0)

    logger.info(
        "Aligned dataset: %d observations from %s to %s",
        len(common_idx),
        common_idx[0].date(),
        common_idx[-1].date(),
    )
    return excess_returns, factors_aligned


# ---------------------------------------------------------------------------
# Train / Test Split
# ---------------------------------------------------------------------------

def train_test_split_by_date(
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    split_date: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split excess returns and factors into in-sample and out-of-sample periods.

    Parameters
    ----------
    excess_returns : pd.DataFrame
    factors : pd.DataFrame
    split_date : str
        Date string marking the start of the out-of-sample period.

    Returns
    -------
    Tuple: (ret_train, ret_test, fac_train, fac_test)
    """
    split_ts = pd.Timestamp(split_date)

    ret_train = excess_returns.loc[excess_returns.index < split_ts]
    ret_test = excess_returns.loc[excess_returns.index >= split_ts]
    fac_train = factors.loc[factors.index < split_ts]
    fac_test = factors.loc[factors.index >= split_ts]

    logger.info(
        "Train: %d obs (%s to %s) | Test: %d obs (%s to %s)",
        len(ret_train), ret_train.index[0].date(), ret_train.index[-1].date(),
        len(ret_test), ret_test.index[0].date(), ret_test.index[-1].date(),
    )
    return ret_train, ret_test, fac_train, fac_test
