import numpy as np, pandas as pd, yfinance as yf, matplotlib.pyplot as plt

tickers = ["AAPL", "GOOG", "NVDA", "MSFT", "AMZN"]
# tickers = ["GME", "AMC", "RIVN", "LCID", "SNAP"]

# price fetch
data = yf.download(tickers, period="3y", progress=False, auto_adjust=False)
print(data.tail())

# clean to adjusted close prices
if isinstance(data.index, pd.MultiIndex):
    df = data["Adj Close"].dropna(how="any")
else:
    if set(tickers).issubset(data.columns):
        df = data[tickers].dropna(how="any")
    elif "Close" in data.columns:
        df = data[["Close"]].dropna(how="any")
    else:
        raise RuntimeError("unexpected data format")

logr = np.log(df).diff().dropna()  # daily log returns
s0 = df.iloc[-1].values.astype(float)  # latest prices

T = 1.0        # 1 year horizon
steps = 252    # trading days
paths = 5000
seed = 123
dt = T / steps

# annualised drift and covariance from historical log returns
mu = logr.mean().values / dt + 0.5 * (logr.std(ddof=1).values * np.sqrt(steps)) ** 2
sigma = logr.cov().values * steps

# correlated brownian motion via cholesky decomposition of covariance
rng = np.random.default_rng(seed)
L = np.linalg.cholesky(sigma * dt)
Z = rng.standard_normal((steps, paths, len(s0)))
corr = (Z.reshape(steps * paths, len(s0)) @ L.T).reshape(steps, paths, len(s0))

drift = (mu - 0.5 * np.diag(sigma)) * dt
inc = drift[None, None, :] + corr
logp = np.vstack([np.zeros((1, paths, len(s0))), np.cumsum(inc, axis=0)])

# (steps + 1, paths, assets)
assets = s0[None, None, :] * np.exp(logp)

# equal weighted portfolio
w = np.repeat(1 / len(s0), len(s0))
portfolio = (assets * w.reshape(1, 1, -1)).sum(axis=2)  # (steps + 1, paths)

ST = portfolio[-1]  # terminal values across all paths
p5, p50, p95 = np.percentile(ST, [5, 50, 95])
print(f"start: {np.sum(s0 * w):.2f}  |  5% = {p5:.2f}  |  50% = {p50:.2f}  |  95% = {p95:.2f}")

# plot a random sample of paths
plt.figure(figsize=(9, 4))
for i in rng.choice(paths, size=min(200, paths), replace=False):
    plt.plot(portfolio[:, i], color="tab:blue", alpha=0.4, linewidth=0.6)
plt.axhline(np.sum(s0 * w), color="k", linestyle="--")
plt.title("sample portfolio paths")
plt.xlabel("Day")
plt.ylabel("Portfolio value")
plt.tight_layout()
plt.show()
