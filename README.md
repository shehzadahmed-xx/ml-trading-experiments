# ML Trading Experiments

Early-stage ML/AI experiments for algorithmic trading on Dhaka Stock Exchange (DSE) and crypto markets.

## Experiments Conducted

### 1. LSTM Model (`LSTM model.py`)
- **Architecture**: LSTM(50) + Dense(1) with sigmoid activation
- **Features**: Close price, MA5, RSI, Returns
- **Target**: Binary buy/sell signal (Close > MA5)
- **Backtesting**: Backtrader integration
- **Outcome**: Tested on DSE data, moved to rule-based after overfitting observed

### 2. Random Forest Classifier (`ml stock predictor .py`)
- **Model**: RandomForestClassifier (100 trees)
- **Features**: Close, MA5, RSI, Return
- **Data Source**: bdshare API (DSE historical data)
- **Evaluation**: Classification report, buy/sell signal generation
- **Outcome**: Strong in-sample, weak out-of-sample on thin DSE data

### 3. Hidden Markov Model (`hmm.py`)
- **Model**: GaussianHMM with grid search (2-6 hidden states)
- **Features**: Returns, rolling volatility
- **Purpose**: Regime detection (bull/bear market states)
- **Backtesting**: Backtrader strategy integration
- **Outcome**: Regime detection works, but regime-based trading not robust on DSE

### 4. Directional Change (`directinal change .py`)
- **Type**: Custom algorithm (not ML)
- **Purpose**: Trend detection using directional change methodology
- **Outcome**: Evolved into DC+VWAP-EMA strategy

### 5. Polynomial Regression (`compares polynomial regression, linear r.py`)
- **Models Compared**: Polynomial regression vs Linear regression
- **Features**: Price-based features with volatility regime
- **Outcome**: Polynomial showed overfitting, linear more robust

### 6. Polynomial + Volatility Regime (`Generates buy:sell signals based on the polynomial fit and volatility regime.py`)
- **Type**: Hybrid polynomial + regime-based
- **Outcome**: More robust than pure polynomial, but still not production-ready

## Key Learnings

1. **DSE Data is Too Thin**: Thin trading volume makes ML models prone to overfitting
2. **Walk-Forward Validation is Critical**: Without proper out-of-sample testing, all models showed perfect backtest results
3. **Rule-Based is More Robust**: Evolved to DC+VWAP-EMA after ML experiments showed overfitting
4. **Feature Engineering Matters**: RSI, MA, volatility features work but need regime-awareness

## Current Approach

After testing LSTM, Random Forest, HMM, and polynomial regression — all showed overfitting on DSE data.
Moved to rule-based DC+VWAP-EMA with:
- 8-fold walk-forward validation (87.5% folds profitable)
- 10K Monte Carlo simulations (99.3% probability of profit)
- Live trading since September 2025 (+117% return)

## Tech Stack

- Python, TensorFlow, Keras
- Scikit-learn, RandomForest
- hmmlearn (GaussianHMM)
- Backtrader
- pandas, NumPy, Matplotlib, Seaborn
- TA-Lib, ta library
- bdshare (DSE data API)