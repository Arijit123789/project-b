import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, t

st.title("Portfolio Risk Assessment & VaR Calculator (95% Confidence)")

tickers = st.multiselect("Select Tech Stocks", ["AAPL", "MSFT", "GOOGL", "AMZN"], default=["AAPL", "MSFT", "GOOGL", "AMZN"])
start_date = "2020-01-01"
end_date = "2024-01-01"

if st.button("Calculate Portfolio VaR"):
    data = yf.download(tickers, start=start_date, end=end_date)['Adj Close']
    log_returns = np.log(data / data.shift(1)).dropna()
    weights = np.repeat(1/len(tickers), len(tickers))
    portfolio_returns = log_returns.dot(weights)

    mu = portfolio_returns.mean()
    sigma = portfolio_returns.std()

    var_norm = norm.ppf(0.05, mu, sigma)
    var_t = t.ppf(0.05, df=5, loc=mu, scale=sigma)

    st.subheader("Results")
    st.write(f"Average Daily Return: **{mu:.4%}**")
    st.write(f"Volatility (Std Dev): **{sigma:.4%}**")
    st.write(f"1-Day 95% VaR (Normal): **{-var_norm:.4%}**")
    st.write(f"1-Day 95% VaR (t-Distribution): **{-var_t:.4%}**")

    fig, ax = plt.subplots()
    portfolio_returns.hist(bins=50, density=True, alpha=0.6)
    x = np.linspace(portfolio_returns.min(), portfolio_returns.max(), 100)
    ax.plot(x, norm.pdf(x, mu, sigma), label='Normal Fit')
    ax.plot(x, t.pdf(x, df=5, loc=mu, scale=sigma), label="t-Distribution Fit")
    ax.legend()
    st.pyplot(fig)
