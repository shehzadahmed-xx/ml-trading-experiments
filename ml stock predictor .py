import os
import pandas as pd
import numpy as np
import talib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pickle
import matplotlib.pyplot as plt
from datetime import datetime
from bdshare import get_basic_hist_data
import matplotlib.dates as mdates

# Directory and file paths
directory_path = '/Users/shehzad/Downloads/Dhaka Stock Exchange Historical Data/Unadjusted Data'
model_file_path = 'trained_model.pkl'
scaler_file_path = 'scaler.pkl'

# Ensure directory exists
if not os.path.isdir(directory_path):
    raise FileNotFoundError(f"Directory not found: {directory_path}")

# Dictionary to hold DataFrames for each stock
stock_data = {}

# Load stock data from CSVs
for filename in os.listdir(directory_path):
    if filename.endswith('.csv'):
        stock_name = os.path.splitext(filename)[0].replace('_data', '')  # Extract stock name
        file_path = os.path.join(directory_path, filename)
        df = pd.read_csv(file_path)
        df.rename(columns=lambda x: x.strip().lower(), inplace=True)
        df.rename(columns={'date': 'Date', 'close': 'Close'}, inplace=True)
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df.set_index('Date', inplace=True)
        df.sort_index(inplace=True)
        stock_data[stock_name] = df

# Combine all stock DataFrames into one
data = pd.concat(stock_data.values(), keys=stock_data.keys(), names=['Stock'])
data.reset_index(level=0, inplace=True)

# Feature engineering
def feature_engineering(df):
    df['MA5'] = df.groupby('Stock')['Close'].transform(lambda x: x.rolling(window=5).mean())
    df['RSI'] = df.groupby('Stock')['Close'].transform(lambda x: talib.RSI(x, timeperiod=14))
    df['Return'] = df.groupby('Stock')['Close'].transform(lambda x: x.pct_change())
    df['Signal'] = (df['Close'] > df['MA5']).astype(int)
    df.dropna(inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df

data = feature_engineering(data)

# Define features and target
features = ['Close', 'MA5', 'RSI', 'Return']
X = data[features]
y = data['Signal']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Load or train model
if os.path.exists(model_file_path):
    with open(model_file_path, 'rb') as model_file:
        model = pickle.load(model_file)
    
    # Load scaler
    if os.path.exists(scaler_file_path):
        with open(scaler_file_path, 'rb') as scaler_file:
            scaler = pickle.load(scaler_file)
else:
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    with open(model_file_path, 'wb') as model_file:
        pickle.dump(model, model_file)
    with open(scaler_file_path, 'wb') as scaler_file:
        pickle.dump(scaler, scaler_file)

# Predict and evaluate
y_test_pred = model.predict(X_test)
print(classification_report(y_test, y_test_pred))

# Function to calculate buy/sell signals
def calculate_buy_sell_signals(df):
    df['Buy_Signal'] = np.where(df['Predicted_Signal'] == 1, 1, 0)
    df['Sell_Signal'] = np.where(df['Predicted_Signal'] == 0, -1, 0)
    return df

# Prepare features for prediction
def prepare_features(df):
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
    df['Return'] = df['Close'].pct_change()
    features = df[['Close', 'MA5', 'RSI', 'Return']].fillna(0)
    return features

# Process the prediction data for the model
def process_prediction_data(df, stock_name):
    df['Stock'] = stock_name  # Add stock column with the stock name
    df = feature_engineering(df)  # Apply feature engineering
    features = prepare_features(df)
    
    # Debugging prints
    print("Prepared features:")
    print(features.head())
    
    X = scaler.transform(features)  # Standardize features with saved scaler
    
    # Debugging prints
    print("Transformed features:")
    print(X[:5])  # Print first 5 rows of transformed features
    return df, X

# When predicting and plotting
def plot_signals(df):
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['Close'], label='Close Price', color='black', alpha=0.5)
    plt.plot(df.index, df['MA5'], label='5-Day MA', color='blue', linestyle='--')

    buy_signals = df[df['Buy_Signal'] == 1]
    plt.plot(buy_signals.index, buy_signals['Close'], '^', markersize=10, color='g', label='Buy Signal')

    sell_signals = df[df['Sell_Signal'] == -1]
    plt.plot(sell_signals.index, sell_signals['Close'], 'v', markersize=10, color='r', label='Sell Signal')

    plt.title('Stock Price with Buy and Sell Signals')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Get stock code from user
stock_code = input("Enter the stock code: ").strip()

# Set date range
current_date = datetime.now().strftime('%Y-%m-%d')
start_date = '2024-01-01'

# Fetch historical OHLCV data for the given stock
df = get_basic_hist_data(start_date, current_date, stock_code)

# Rename columns for consistency
df.rename(columns={'close': 'Close', 'date': 'Date'}, inplace=True)

# Ensure 'Date' column is in datetime format
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Set 'Date' as the index
df.set_index('Date', inplace=True)

# Sort by date to ensure the data is in chronological order
df.sort_index(inplace=True)

# Check the DataFrame content and columns before processing
print("Columns in the DataFrame:", df.columns)
print("First few rows of the DataFrame:")
print(df.head())

# Ensure 'Close' column exists after renaming
if 'Close' not in df.columns:
    raise KeyError("The 'Close' column is missing from the DataFrame!")

# Reset index to make 'Date' a column again if needed
df.reset_index(inplace=True)

# Process the prediction data for the model
df, X = process_prediction_data(df, stock_code)
df['Predicted_Signal'] = model.predict(X)

# Debugging prints
print("Predicted signals:")
print(df[['Date', 'Close', 'Predicted_Signal']].head())

# Calculate buy and sell signals
df = calculate_buy_sell_signals(df)

# Calculate holding return
def calculate_holding_return(df):
    initial_price = df['Close'].iloc[0]
    final_price = df['Close'].iloc[-1]
    holding_return = (final_price - initial_price) / initial_price
    return holding_return

# Calculate strategy return
def calculate_strategy_return(df):
    buy_prices = df[df['Buy_Signal'] == 1]['Close']
    sell_prices = df[df['Sell_Signal'] == -1]['Close']
    
    # Ensure buy and sell prices are aligned
    buy_prices = buy_prices.reset_index(drop=True)
    sell_prices = sell_prices.reset_index(drop=True)
    
    total_strategy_return = 0
    for buy_price, sell_price in zip(buy_prices, sell_prices):
        total_strategy_return += (sell_price - buy_price) / buy_price
    
    return total_strategy_return

# Calculate returns
holding_return = calculate_holding_return(df)
strategy_return = calculate_strategy_return(df)

print(f'Holding Return: {holding_return * 100:.2f}%')
print(f'Strategy Return: {strategy_return * 100:.2f}%')

# Plot to verify
plot_signals(df)