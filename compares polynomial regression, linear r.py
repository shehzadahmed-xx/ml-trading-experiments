import numpy as np
import pandas as pd
from bdshare import get_basic_hist_data
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Function to get stock data
def get_stock_data(stock_code, start_date, end_date):
    df = get_basic_hist_data(start=start_date, end=end_date, code=stock_code)
    df.reset_index(inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    return df

# Data preparation
def prepare_data(df):
    df = df.copy()  # Ensure you're working with a copy
    df['target'] = df['close'].shift(-1)  # Predict the next day's close price
    df.dropna(inplace=True)
    features = ['open', 'high', 'low', 'close', 'volume']  # Adjust based on feature engineering
    return df[features], df['target']

# Evaluate model performance
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.2f}")

# Plot residuals
def plot_residuals(y_true, y_pred, model_name):
    print(f"y_true type: {type(y_true)}, length: {len(y_true)}")
    print(f"y_pred type: {type(y_pred)}, length: {len(y_pred)}")

    # Convert to numpy arrays if they're not already
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Ensure both arrays are 1D
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    print(f"After conversion - y_true shape: {y_true.shape}, y_pred shape: {y_pred.shape}")

    # Ensure y_true and y_pred have the same length
    min_length = min(len(y_true), len(y_pred))
    y_true = y_true[:min_length]
    y_pred = y_pred[:min_length]

    print(f"After trimming - y_true shape: {y_true.shape}, y_pred shape: {y_pred.shape}")

    residuals = y_true - y_pred
    print(f"Residuals shape: {residuals.shape}")

    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, color='blue', alpha=0.5)
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f'Residuals for {model_name}')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.show()

# Simulate trading strategy
def simulate_trading_strategy(predictions, actual_prices):
    capital = 10000
    shares = 0
    
    # Ensure predictions and actual_prices are numpy arrays
    predictions = np.array(predictions)
    actual_prices = np.array(actual_prices)
    
    # Ensure both arrays have the same length
    min_length = min(len(predictions), len(actual_prices))
    predictions = predictions[:min_length]
    actual_prices = actual_prices[:min_length]
    
    for i in range(1, len(predictions)):  # Start from 1 to avoid index -1
        if predictions[i] > actual_prices[i-1]:  # Buy signal
            shares_to_buy = capital // actual_prices[i]
            shares += shares_to_buy
            capital -= shares_to_buy * actual_prices[i]
        elif predictions[i] < actual_prices[i-1]:  # Sell signal
            capital += shares * actual_prices[i]
            shares = 0
    
    # Sell all remaining shares at the end
    final_capital = capital + shares * actual_prices[-1]
    return final_capital

# Main process
def main(stock_code):
    # Load data
    df = get_stock_data(stock_code, '2010-01-01', '2024-08-01')
    
    # Train/test split
    train_data = df[df.index < '2024-01-01']
    test_data = df[df.index >= '2024-01-01']
    
    # Prepare data
    X_train, y_train = prepare_data(train_data)
    X_test, y_test = prepare_data(test_data)

    # 1. Polynomial Regression
    poly = PolynomialFeatures(degree=3)
    X_poly_train = poly.fit_transform(X_train)
    poly_model = LinearRegression().fit(X_poly_train, y_train)
    X_poly_test = poly.transform(X_test)
    poly_predictions = poly_model.predict(X_poly_test)
    evaluate_model(y_test, poly_predictions, 'Polynomial Regression')
    plot_residuals(y_test, poly_predictions, 'Polynomial Regression')

    # 2. Linear Regression
    lin_model = LinearRegression().fit(X_train, y_train)
    lin_predictions = lin_model.predict(X_test)
    evaluate_model(y_test, lin_predictions, 'Linear Regression')
    plot_residuals(y_test, lin_predictions, 'Linear Regression')

    # 3. ARIMA
    arima_model = ARIMA(train_data['close'], order=(5, 1, 0)).fit()
    arima_predictions = arima_model.forecast(steps=len(test_data))

    # Ensure predictions match test length
    arima_predictions = arima_predictions[:len(y_test)]
    
    # Evaluate ARIMA model
    evaluate_model(y_test, arima_predictions, 'ARIMA')
    print(f"y_test type: {type(y_test)}, shape/length: {y_test.shape if hasattr(y_test, 'shape') else len(y_test)}")
    print(f"arima_predictions type: {type(arima_predictions)}, shape/length: {arima_predictions.shape if hasattr(arima_predictions, 'shape') else len(arima_predictions)}")
    plot_residuals(y_test, arima_predictions, 'ARIMA')

    # 4. Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    evaluate_model(y_test, rf_predictions, 'Random Forest')
    plot_residuals(y_test, rf_predictions, 'Random Forest')

    # Simulate trading strategies
    buy_and_hold_returns = (test_data['close'].iloc[-1] - test_data['close'].iloc[0]) / test_data['close'].iloc[0] * 100
    poly_final_capital = simulate_trading_strategy(poly_predictions, test_data['close'].values)
    lin_final_capital = simulate_trading_strategy(lin_predictions, test_data['close'].values)
    arima_final_capital = simulate_trading_strategy(arima_predictions, test_data['close'].values)
    rf_final_capital = simulate_trading_strategy(rf_predictions, test_data['close'].values)

    print(f"Final Capital with Polynomial Regression: {poly_final_capital:.2f}")
    print(f"Final Capital with Linear Regression: {lin_final_capital:.2f}")
    print(f"Final Capital with ARIMA: {arima_final_capital:.2f}")
    print(f"Final Capital with Random Forest: {rf_final_capital:.2f}")
    print(f"Buy and Hold Returns: {buy_and_hold_returns:.2f}%")

# Example usage
main(stock_code='BSRMSTEEL')
