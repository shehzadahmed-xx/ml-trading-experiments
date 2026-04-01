import numpy as np
import pandas as pd
from bdshare import get_basic_hist_data
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import talib

# 1. Get Stock Data Using bdshare
def get_stock_data(stock_code, start_date, end_date):
    df = get_basic_hist_data(start=start_date, end=end_date, code=stock_code)
    df.reset_index(inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    return df

# 2. Polynomial Fitting with Degree Optimization
def polynomial_fitting(df, degree_range=[2, 3, 4, 5]):
    X = np.arange(len(df)).reshape(-1, 1)
    y = df['close'].values
    best_degree = None
    best_score = float('inf')
    
    for degree in degree_range:
        poly = PolynomialFeatures(degree=degree)
        X_poly = poly.fit_transform(X)
        model = LinearRegression()
        scores = cross_val_score(model, X_poly, y, cv=5, scoring='neg_mean_squared_error')
        mean_score = -scores.mean()
        if mean_score < best_score:
            best_score = mean_score
            best_degree = degree

    print(f"Best Polynomial Degree: {best_degree}")
    
    poly = PolynomialFeatures(degree=best_degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)
    return model, poly

# 3. Drift Adjustment Using GBM
def simulate_gbm(df, future_days=30, simulations=100):
    drift = df['close'].pct_change().mean()
    volatility = df['close'].pct_change().std()
    S0 = df['close'].iloc[-1]
    T = 1
    N = 252
    dt = T / N
    price_paths = []
    
    for _ in range(simulations):
        prices = [S0]
        for _ in range(future_days):
            dS = drift * prices[-1] * dt + volatility * prices[-1] * np.random.normal() * np.sqrt(dt)
            prices.append(prices[-1] + dS)
        price_paths.append(prices)
    
    return price_paths

# 4. Volatility Regime Detection using Bollinger Bands
def add_volatility_and_bollinger_bands(df):
    df['MA5'] = df['close'].rolling(window=5).mean()
    df['MA20'] = df['close'].rolling(window=20).mean()
    df['BB_up'], df['BB_mid'], df['BB_low'] = talib.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
    df['volatility'] = df['close'].pct_change().rolling(window=20).std()
    df['volatility_regime'] = np.where(df['volatility'] > 0.02, 'High Volatility', 'Low Volatility')

# 5. Generate Buy/Sell Signals
def generate_signals(df, model, poly, price_paths):
    X = np.arange(len(df)).reshape(-1, 1)
    X_poly = poly.transform(X)
    df['polynomial_fit'] = model.predict(X_poly)

    mean_simulated_prices = np.mean(price_paths, axis=0)[:len(df)]
    
    df['Buy'] = (df['volatility_regime'] == 'Low Volatility') & (df['polynomial_fit'] > df['close'])
    df['Take_Profit_Sell'] = df['close'].shift(1) > (df['MA5'].shift(1) * 1.03)
    df['Sell'] = (df['volatility_regime'] == 'High Volatility') & (df['polynomial_fit'] < df['close'].shift(1)) | df['Take_Profit_Sell']
    
    # Plotting the close prices and signals
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['close'], label='Close Prices')
    plt.plot(df[df['Buy']].index, df[df['Buy']]['close'], '^', label='Buy Signal', markersize=10, color='g')
    plt.plot(df[df['Sell']].index, df[df['Sell']]['close'], 'v', label='Sell Signal', markersize=10, color='r')
    plt.title('Buy/Sell Signals')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
    
    # Plot polynomial fit
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['close'], label='Close Prices', color='blue')
    plt.plot(df.index, df['polynomial_fit'], label='Polynomial Fit', color='orange', linestyle='--')
    plt.title('Stock Price and Polynomial Fit')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

    # Plot volatility regime
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['volatility'], label='Volatility', color='purple')
    plt.axhline(y=0.02, color='red', linestyle='--', label='High Volatility Threshold')
    plt.title('Volatility Over Time')
    plt.xlabel('Date')
    plt.ylabel('Volatility')
    plt.legend()
    plt.show()

    # Plot Bollinger Bands
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['close'], label='Close Prices', color='blue')
    plt.plot(df.index, df['BB_up'], label='Bollinger Upper Band', color='red', linestyle='--')
    plt.plot(df.index, df['BB_mid'], label='Bollinger Middle Band', color='green', linestyle='--')
    plt.plot(df.index, df['BB_low'], label='Bollinger Lower Band', color='red', linestyle='--')
    plt.fill_between(df.index, df['BB_up'], df['BB_low'], color='lightgray', alpha=0.5)
    plt.title('Bollinger Bands')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

# 6. Backtest the strategy
def backtest_strategy(df):
    capital = 100000  # Initial capital
    positions = []
    for i in range(1, len(df)):
        if df['Buy'].iloc[i]:
            buy_price = df['close'].iloc[i]
            positions.append(('Buy', buy_price))
        elif (df['Sell'].iloc[i] and positions) or (df['Take_Profit_Sell'].iloc[i] and positions):
            buy_position = positions.pop(0)
            sell_price = df['close'].iloc[i]
            profit = (sell_price - buy_position[1]) / buy_position[1]
            capital += capital * profit
    print(f"Final Capital after Backtesting: {capital}")

# Complete Pipeline
def main(stock_code, start_date, end_date):
    df = get_stock_data(stock_code, start_date, end_date)
    
    # Polynomial fitting
    model, poly = polynomial_fitting(df)
    
    # GBM Simulation
    price_paths = simulate_gbm(df)
    
    # Add Volatility and Bollinger Bands
    add_volatility_and_bollinger_bands(df)
    
    # Generate Buy/Sell Signals
    generate_signals(df, model, poly, price_paths)
    
    # Backtest Strategy
    backtest_strategy(df)

# Example usage:
main(stock_code='BSRMSTEEL', start_date='2024-01-01', end_date='2024-08-01')