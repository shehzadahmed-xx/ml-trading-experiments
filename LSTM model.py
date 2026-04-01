import os
import pandas as pd
import numpy as np
import talib
import backtrader as bt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split

# Data loading and preprocessing
def load_and_preprocess_data(directory_path):
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    
    stock_data = {}
    for filename in os.listdir(directory_path):
        if filename.endswith('.csv'):
            stock_name = os.path.splitext(filename)[0].replace('_data', '')
            file_path = os.path.join(directory_path, filename)
            df = pd.read_csv(file_path)
            df.rename(columns=lambda x: x.strip().lower(), inplace=True)
            df.rename(columns={'date': 'Date', 'close': 'Close'}, inplace=True)
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            stock_data[stock_name] = df
    
    data = pd.concat(stock_data.values(), keys=stock_data.keys(), names=['Stock'])
    data.reset_index(level=0, inplace=True)
    return data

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

# LSTM model creation and training
def create_and_train_lstm_model(X, y):
    model = Sequential([
        LSTM(50, activation='relu', input_shape=(X.shape[1], X.shape[2])),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=50, batch_size=32, validation_split=0.2, verbose=1)
    return model

# Backtrader Strategy using LSTM predictions
class LSTMStrategy(bt.Strategy):
    params = (('model_path', None),)

    def __init__(self):
        self.model = load_model(self.params.model_path)
        self.data_close = self.datas[0].close
        self.order = None

    def next(self):
        if self.order:
            return

        features = np.array([
            self.data_close[0],
            self.data.MA5[0],
            self.data.RSI[0],
            self.data.Return[0]
        ]).reshape(1, 1, -1)  # Reshape for LSTM input

        prediction = self.model.predict(features)[0][0]

        if prediction > 0.5 and not self.position:
            self.order = self.buy()
        elif prediction <= 0.5 and self.position:
            self.order = self.sell()

# Main execution
if __name__ == "__main__":
    # Load and preprocess data
    directory_path = '/Users/shehzad/Downloads/Dhaka Stock Exchange Historical Data/Unadjusted Data'
    raw_data = load_and_preprocess_data(directory_path)
    processed_data = feature_engineering(raw_data)

    # Prepare data for LSTM
    features = ['Close', 'MA5', 'RSI', 'Return']
    X = processed_data[features].values
    y = processed_data['Signal'].values

    # Reshape X for LSTM input (samples, time steps, features)
    X = X.reshape((X.shape[0], 1, X.shape[1]))

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train LSTM model
    model = create_and_train_lstm_model(X_train, y_train)

    # Save the model
    model.save('lstm_model.h5')

    # Backtest the strategy
    cerebro = bt.Cerebro()

    # Add data feed
    data = bt.feeds.PandasData(dataname=processed_data)
    cerebro.adddata(data)

    # Add strategy
    cerebro.addstrategy(LSTMStrategy, model_path='lstm_model.h5')

    # Set initial capital
    cerebro.broker.setcash(100000.0)

    # Add analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe_ratio')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')

    # Run the strategy
    results = cerebro.run()

    # Print results
    strat = results[0]
    print(f"Sharpe Ratio: {strat.analyzers.sharpe_ratio.get_analysis()['sharperatio']:.3f}")
    print(f"Max Drawdown: {strat.analyzers.drawdown.get_analysis()['max']['drawdown']:.2f}%")
    print(f"Total Return: {strat.analyzers.returns.get_analysis()['rtot']:.2f}%")

    # Plot the results
    cerebro.plot()