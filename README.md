# Monte Carlo Portfolio Simulation

Simulates 1-year price paths for an equal-weighted equity portfolio using geometric Brownian motion with correlated assets.

## What it does

- Fetches 3 years of adjusted close prices via `yfinance`
- Estimates annualised drift and covariance from daily log returns
- Generates 5,000 correlated paths via Cholesky decomposition
- Reports the 5th / 50th / 95th percentile of terminal portfolio value
- Plots a 200-path sample

## Setup

```bash
pip install numpy pandas yfinance matplotlib
python MonteCarloSimulation.py
```

## Tickers

Default: `AAPL, GOOG, NVDA, MSFT, AMZN`

Swap in the commented-out line for a meme-stock basket, or replace with any list of valid Yahoo Finance tickers.
