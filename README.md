# Fama-French Three-Factor Alpha Model

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/statsmodels-OLS%20%2B%20HAC-green" />
  <img src="https://img.shields.io/badge/Kenneth%20French-Data%20Library-orange" />
  <img src="https://img.shields.io/github/license/tashrifulkabir34-lang/fama-french-alpha-model" />
  <img src="https://img.shields.io/badge/CI-GitHub%20Actions-informational?logo=github-actions" />
</p>

> A production-grade implementation of the **Fama-French three-factor regression model** for estimating fund alpha. Includes HAC-robust OLS regression, factor exposure dashboards, and out-of-sample performance evaluation — all driven by live data from the Kenneth French Data Library.

---

## Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Factor Exposure Dashboard](#factor-exposure-dashboard)
- [Out-of-Sample Results](#out-of-sample-results)
- [Limitations & Lessons Learned](#limitations--lessons-learned)
- [References](#references)

---

## Overview

This tool estimates **Jensen's alpha** and **factor loadings** for any portfolio of securities using the Fama-French three-factor model:

$$R_i - R_f = \alpha_i + \beta_{mkt}(R_m - R_f) + \beta_{smb} \cdot SMB + \beta_{hml} \cdot HML + \varepsilon_i$$

Where:

| Term | Description |
|---|---|
| $R_i - R_f$ | Fund excess return over the risk-free rate |
| $\alpha_i$ | Jensen's alpha — abnormal return not explained by factor exposure |
| $\beta_{mkt}$ | Sensitivity to the market risk premium (Mkt-RF) |
| $\beta_{smb}$ | Sensitivity to the size factor (Small Minus Big) |
| $\beta_{hml}$ | Sensitivity to the value factor (High Minus Low) |

**Key features:**

- Live factor data from [Kenneth French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) via `pandas-datareader`
- OLS with **Newey-West HAC standard errors** (6-lag) to correct for autocorrelation and heteroskedasticity
- In-sample regression + **out-of-sample alpha evaluation**
- Regression diagnostics (Ljung-Box, Breusch-Pagan)
- Full visualization dashboard: factor exposures, rolling alpha, OOS residuals
- Export to CSV and Markdown report
- Full test suite with `pytest`

---

## Methodology

### 1. Data Construction

**Factor data** is pulled directly from Kenneth French's Data Library using `pandas-datareader`. The three factors — Market Excess Return (Mkt-RF), Small-Minus-Big (SMB), and High-Minus-Low (HML) — are computed monthly from a universe of NYSE, AMEX, and NASDAQ stocks.

**Fund returns** are downloaded from Yahoo Finance via `yfinance`. Monthly adjusted closing prices are converted to simple percentage returns. Excess returns are computed by subtracting the monthly risk-free rate (1-month T-bill) provided by French's dataset.

**Assumption:** All return series are aligned on a common monthly calendar index. Any ticker with incomplete data is dropped automatically.

### 2. OLS Regression with HAC Standard Errors

The core model uses Ordinary Least Squares (OLS) estimated via `statsmodels`. Standard OLS standard errors are inconsistent in the presence of autocorrelation or conditional heteroskedasticity in return residuals — both of which are common in financial data.

We use the **Newey-West (1987) HAC estimator** with `maxlags=6`, which is the conventional choice for monthly return data (approximately one semester of lags). This ensures that t-statistics and p-values for alpha are asymptotically valid.

H₀: α = 0 (no abnormal return). Rejection at the 5% level (two-tailed HAC t-test) implies statistically significant alpha.

### 3. Train / Test Split

The dataset is split at a configurable date (default: **2020-01-01**):

- **In-sample (training):** 2005–2019 — used to estimate factor loadings and alpha
- **Out-of-sample (test):** 2020–present — used to evaluate alpha persistence

The in-sample model is never re-estimated on test data. Out-of-sample alpha residuals are defined as:

$$\hat{\alpha}_{OOS,t} = (R_{i,t} - R_{f,t}) - (\hat{\beta}_{mkt} \cdot MktRF_t + \hat{\beta}_{smb} \cdot SMB_t + \hat{\beta}_{hml} \cdot HML_t)$$

This measures how much of the fund's return the model fails to explain — a forward-looking proxy for alpha persistence.

### 4. Regression Diagnostics

After estimation we run:

- **Ljung-Box test** (lags 1 and 5): tests for remaining serial autocorrelation in residuals. If rejected, the HAC correction becomes especially important.
- **Breusch-Pagan test**: tests for heteroskedasticity in residuals. Rejection further motivates the use of HAC standard errors over conventional OLS SEs.

### 5. Factor Exposure Dashboard

Five chart types are generated and saved to `results/`:

1. **Factor Exposure Bar Chart** — β_mkt, β_smb, β_hml per fund
2. **Alpha Significance Chart** — annualised alpha with significance colour coding
3. **Cumulative Return Chart** — actual vs. FF3-fitted cumulative excess returns
4. **Rolling Alpha Chart** — 24-month rolling annualised alpha
5. **OOS Alpha Residual Chart** — cumulative out-of-sample alpha gap

### 6. Assumptions

- Factor exposures (betas) are assumed **constant** over the full in-sample period
- Returns are assumed to be **stationary** (supported by decades of empirical literature)
- The model is linear in factors; non-linear exposures (e.g., options payoffs) are not captured
- Monthly frequency is used throughout; daily estimation would yield higher noise

---

## Project Structure

```
fama-french-alpha-model/
│
├── src/
│   ├── data/
│   │   └── data_loader.py         # FF3 factor + fund return downloads, alignment
│   ├── models/
│   │   └── ff3_model.py           # OLS + HAC regression, FF3Result dataclass, diagnostics
│   ├── visualization/
│   │   └── charts.py              # All matplotlib charts + dashboard generator
│   └── utils/
│       └── utils.py               # Logging, CSV export, perf metrics, markdown report
│
├── tests/
│   ├── test_data_loader.py        # Data alignment and split tests
│   ├── test_ff3_model.py          # Regression accuracy, OOS, diagnostics
│   └── test_utils.py              # Performance metrics and OOS metric tests
│
├── notebooks/
│   └── fama_french_analysis.ipynb # Interactive full-walkthrough notebook
│
├── results/                       # Auto-generated outputs (gitignored)
│   └── .gitkeep
│
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI (Python 3.9, 3.10, 3.11)
│
├── run_analysis.py                # CLI entry point
├── requirements.txt
├── setup.py
├── pytest.ini
└── README.md
```

---

## Quickstart

### 1. Clone

```bash
git clone https://github.com/tashrifulkabir34-lang/fama-french-alpha-model.git
cd fama-french-alpha-model
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Analysis

```bash
python run_analysis.py
```

Default settings analyse **SPY, QQQ, IWM, EFA, AGG** from 2005 to present, splitting at 2020.

### 4. Custom Configuration

```bash
python run_analysis.py \
  --tickers SPY QQQ ARKK \
  --start 2015-01-01 \
  --split 2021-01-01 \
  --frequency monthly \
  --output-dir results
```

### 5. Run Tests

```bash
pytest tests/ -v --cov=src
```

### 6. Launch Notebook

```bash
jupyter notebook notebooks/fama_french_analysis.ipynb
```

---

## Usage

### As a Python Module

```python
from src.data import download_ff3_factors, download_fund_returns, align_returns_and_factors, train_test_split_by_date
from src.models import FamaFrenchModel, run_diagnostics
from src.visualization import generate_dashboard, print_regression_table

# 1. Download data
factors = download_ff3_factors(start="2010-01-01", frequency="monthly")
returns = download_fund_returns(["SPY", "QQQ"], start="2010-01-01", frequency="monthly")

# 2. Align and compute excess returns
excess, factors_aligned = align_returns_and_factors(returns, factors)

# 3. Split into train/test
ret_train, ret_test, fac_train, fac_test = train_test_split_by_date(
    excess, factors_aligned, split_date="2022-01-01"
)

# 4. Fit model
model = FamaFrenchModel(n_lags=6, alpha_level=0.05)
results = model.fit(ret_train, fac_train)

# 5. Print regression table
print(print_regression_table(results).to_string())

# 6. Diagnostics
for ticker, res in results.items():
    print(f"\n{ticker}:")
    print(run_diagnostics(res))

# 7. Out-of-sample
oos = model.predict_alpha(ret_test, fac_test)

# 8. Full dashboard
generate_dashboard(results, ret_train, fac_train, oos, output_dir="results")
```

---

## Factor Exposure Dashboard

After running the analysis, five charts are saved to `results/`:

| File | Description |
|---|---|
| `01_factor_exposures.png` | Grouped bar chart of β_mkt, β_smb, β_hml per ticker |
| `02_alpha_significance.png` | Horizontal alpha chart (green = significant at 5%) |
| `03_cumulative_returns.png` | Actual vs. FF3-fitted cumulative excess returns |
| `04_rolling_alpha.png` | 24-month rolling annualised alpha (shaded) |
| `05_oos_alpha_residuals.png` | Cumulative out-of-sample alpha residuals |

All charts use a dark GitHub-inspired theme with annotated values.

---

## Out-of-Sample Results

The model is validated on a held-out period (default: **2020–present**) that was never used in estimation.

Out-of-sample metrics include:

| Metric | Description |
|---|---|
| **OOS Hit Rate** | % of months where alpha residual > 0 |
| **Mean Ann. Alpha** | Average annualised out-of-sample alpha residual |
| **OOS Info. Ratio** | Annualised mean OOS alpha / annualised OOS alpha vol |
| **Cumulative OOS Alpha** | Compound cumulative alpha residual over the OOS period |

> **Why out-of-sample matters:** In-sample alpha estimates are subject to overfitting. An alpha that was statistically significant in-sample but flat or negative out-of-sample is a red flag for data mining. Conversely, an alpha that persists out-of-sample provides stronger evidence of genuine skill or structural anomaly.

---

## Limitations & Lessons Learned

### Limitations

1. **Constant betas assumption:** The FF3 model assumes factor exposures are stable over time. In practice, fund mandates change, and rolling regressions (shown in the dashboard) frequently reveal beta drift.

2. **US-centric factors:** Kenneth French's standard factors are constructed from US equities. Applying them to international funds (e.g., EFA) introduces specification error, as the global version of the factors would be more appropriate.

3. **Monthly frequency:** Monthly data reduces the number of observations, lowering statistical power for detecting small alphas. A 10-year monthly series yields only ~120 observations — borderline for stable regression estimates.

4. **Survivorship bias:** If tickers are chosen post-hoc based on known performance, results will be overstated. In production, ticker selection should be fixed before looking at returns.

5. **Linear model only:** The FF3 model is linear. Funds with option-like payoffs (e.g., leveraged ETFs, hedge funds) may exhibit non-linear factor exposures that this model cannot capture.

### Potential Improvements

- Add the **Carhart (1997) momentum factor** (MOM) to extend to the FF4 model
- Add the **FF5 factors** (RMW profitability, CMA investment) for a more complete decomposition
- Use **rolling OLS** as the primary estimation method to capture beta drift
- Implement **bootstrap confidence intervals** for alpha alongside the asymptotic HAC intervals
- Extend to **international factor data** from AQR or MSCI for non-US funds
- Add **conditional factor models** that allow betas to vary with macro state variables

### Lessons Learned

- HAC standard errors materially change the significance of alpha in some cases — always correct for serial correlation in return data
- Rolling alpha charts are often more informative than static point estimates — alpha can be regime-dependent
- Out-of-sample evaluation is essential; several tickers show positive in-sample alpha that reverses or decays out-of-sample
- Aligning monthly factor data with fund return data requires careful index handling (period vs. timestamp indexes)

---

## References

- Fama, E. F., & French, K. R. (1993). *Common risk factors in the returns on stocks and bonds.* Journal of Financial Economics, 33(1), 3–56.
- Fama, E. F., & French, K. R. (1992). *The Cross-Section of Expected Stock Returns.* The Journal of Finance.
- Newey, W. K., & West, K. D. (1987). *A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix.* Econometrica, 55(3), 703–708.
- Jensen, M. C. (1968). *The performance of mutual funds in the period 1945–1964.* The Journal of Finance, 23(2), 389–416.
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- [Fama-French Paper (SSRN)](https://ssrn.com/abstract=244153)
- [alphalens GitHub](https://github.com/quantopian/alphalens)

---

<p align="center">
  Built by <a href="https://github.com/tashrifulkabir34-lang">tashrifulkabir34-lang</a> · Python · statsmodels · Kenneth French Data Library
</p>
