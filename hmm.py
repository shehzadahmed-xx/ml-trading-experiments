import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bdshare import get_basic_hist_data
from hmmlearn.hmm import GaussianHMM
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ParameterGrid
import backtrader as bt
from ta import add_all_ta_features

# Fetch historical stock data using bdshare
def fetch_historical_data(symbol, start_date, end_date):
    df = get_basic_hist_data(start_date, end_date, symbol)
    if df is not None and not df.empty:
        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        return df[['close']]
    else:
        print(f"No data found for {symbol}")
        return None

# Resample data to a regular interval (daily or weekly)
def resample_data(df, frequency='D'):
    return df['close'].resample(frequency).ffill()

# Calculate returns (daily, weekly, or monthly)
def calculate_returns(df):
    df['return'] = df['close'].pct_change()
    return df.dropna()

# Handle missing data
def handle_missing_data(df):
    return df.interpolate(method='linear').ffill().bfill()

# Feature engineering: Adding technical indicators
def add_technical_indicators(df):
    df = add_all_ta_features(df, open="close", high="close", low="close", close="close", fillna=True)
    return df

# Calculate rolling volatility
def calculate_volatility(df, window=20):
    df['volatility'] = df['return'].rolling(window=window).std()
    return df

# Normalize or standardize features
def normalize_features(df):
    scaler = StandardScaler()
    df[['return', 'volatility']] = scaler.fit_transform(df[['return', 'volatility']])
    return df

# Preprocess the data
def preprocess_data(df):
    # Resample data to daily frequency
    df = resample_data(df, frequency='D')

    # Calculate returns
    df = calculate_returns(df)

    # Handle missing data
    df = handle_missing_data(df)

    # Feature engineering
    df = add_technical_indicators(df)
    df = calculate_volatility(df)

    # Normalize features
    df = normalize_features(df)

    return df[['return', 'volatility']]

# Build and train the HMM model
def train_hmm(data, n_components):
    model = GaussianHMM(n_components=n_components, covariance_type="full")
    model.fit(data)
    return model

# Optimize HMM parameters
def optimize_hmm_parameters(data):
    best_score = -np.inf
    best_params = None
    param_grid = {'n_components': [2, 3, 4, 5, 6]}
    
    for params in ParameterGrid(param_grid):
        model = train_hmm(data, params['n_components'])
        hidden_states = model.predict(data)
        # Evaluate the model performance (e.g., using likelihood score or other metrics)
        score = model.score(data)
        if score > best_score:
            best_score = score
            best_params = params
            
    return best_params

# Implement a basic backtesting strategy
class HMMStrategy(bt.Strategy):
    params = (('hidden_states', None),)
    
    def __init__(self):
        self.hidden_states = self.params.hidden_states
        self.data_close = self.datas[0].close
        self.state = None
        self.state_idx = 0
    
    def next(self):
        if self.state_idx >= len(self.hidden_states):
            return
        
        # Get current hidden state
        self.state = self.hidden_states[self.state_idx]
        self.state_idx += 1
        
        # Example strategy: Buy if in state 0 (bull market) and sell if in state 1 (bear market)
        if self.state == 0 and not self.position:
            self.buy()
        elif self.state == 1 and self.position:
            self.sell()

# Backtest the model
def backtest_model(stock_data, hidden_states):
    cerebro_instance = bt.Cerebro()
    cerebro_instance.addstrategy(HMMStrategy, hidden_states=hidden_states)
    
    # Add the data to backtrader
    data_feed = bt.feeds.PandasData(dataname=stock_data)
    cerebro_instance.adddata(data_feed)
    
    # Run the backtest
    cerebro_instance.run()
    cerebro_instance.plot()

# Main function to run the HMM model with backtesting and parameter optimization
def run_hmm_model(symbol):
    # Define date range
    start_date = '2020-01-01'
    end_date = datetime.today().strftime('%Y-%m-%d')

    # Fetch historical stock data using bdshare
def fetch_historical_data(symbol, start_date, end_date):
    df = get_basic_hist_data(start_date, end_date, symbol)
    if df is not None and not df.empty:
        print(f"Fetched columns: {df.columns}")  # Add this to inspect columns
        if 'close' not in df.columns:
            print("Error: 'close' column not found. Available columns:", df.columns)
            return None
        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        return df[['close']]
    else:
        print(f"No data found for {symbol}")
        return None

    # Preprocess the data
    processed_data = preprocess_data(stock_data)

    # Optimize HMM parameters
    best_params = optimize_hmm_parameters(processed_data.values)
    print(f"Best HMM Parameters: {best_params}")

    # Train the best HMM model
    hmm_model = train_hmm(processed_data.values, best_params['n_components'])

    # Predict hidden states
    hidden_states = hmm_model.predict(processed_data.values)

    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(stock_data.index, stock_data['close'], label='Stock Prices', color='black')
    plt.scatter(stock_data.index, stock_data['close'], c=hidden_states, cmap='viridis', marker='o', edgecolor='k', label='Hidden States')
    plt.title("Stock Prices and Hidden States")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.colorbar(label='Hidden States')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Backtest the model
    backtest_model(stock_data, hidden_states)

# Example usage
run_hmm_model('ACI')  # Replace 'ACI' with your stock symbol