import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bdshare import get_basic_hist_data
from datetime import datetime

def fetch_historical_data(symbol, start_date, end_date):
    try:
        df = get_basic_hist_data(start_date, end_date, symbol)
        if df is None or df.empty:
            print(f"No data found for {symbol} between {start_date} and {end_date}")
            return None
        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        df = df[(df[['open', 'high', 'low', 'close']] != 0).all(axis=1)]
        return df
    except Exception as e:
        print(f"An error occurred while fetching data: {e}")
        return None

def calculate_directional_change(prices, threshold):
    events = []
    extreme = prices[0]
    direction = 0  # 0 = initial, 1 = upward, -1 = downward

    for i, price in enumerate(prices):
        if direction == 0:  # Looking for the first DC
            if price >= extreme * (1 + threshold):  # Upward DC
                events.append((i, price, 'DC', 1))  # Directional Change upward
                direction = 1
                extreme = price
            elif price <= extreme * (1 - threshold):  # Downward DC
                events.append((i, price, 'DC', -1))  # Directional Change downward
                direction = -1
                extreme = price
        elif direction == 1:  # Upward trend
            if price >= extreme:
                extreme = price
            elif price <= extreme * (1 - threshold):  # Directional change to downward
                events.append((i, extreme, 'OS', 1))  # OverShoot upward
                events.append((i, price, 'DC', -1))  # Directional Change downward
                direction = -1
                extreme = price
        elif direction == -1:  # Downward trend
            if price <= extreme:
                extreme = price
            elif price >= extreme * (1 + threshold):  # Directional change to upward
                events.append((i, extreme, 'OS', -1))  # OverShoot downward
                events.append((i, price, 'DC', 1))  # Directional Change upward
                direction = 1
                extreme = price
    return events

def plot_directional_change(df, symbol, threshold):
    prices = df['close'].values
    events = calculate_directional_change(prices, threshold)

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle(f'{symbol} Directional Change with Overshoot (Threshold: {threshold:.2%})', fontsize=18)

    # Plot the close price with a bold line
    ax.plot(df.index, prices, label='Close Price', color='blue', linewidth=2)

    # Extract event information
    event_dates = [df.index[x[0]] for x in events]
    event_prices = [x[1] for x in events]
    event_types = [x[2] for x in events]  # DC or OS
    event_directions = [x[3] for x in events]  # 1 = upward, -1 = downward

    # Color the background for trends (Green for upward, Red for downward)
    for i in range(1, len(event_dates)):
        color = 'lightgreen' if event_directions[i] > 0 else 'lightcoral'
        ax.axvspan(event_dates[i-1], event_dates[i], facecolor=color, alpha=0.3)

    # Plot DC and OS events with arrows and annotations
    for i in range(len(event_dates)):
        if event_types[i] == 'DC':
            color = 'green' if event_directions[i] > 0 else 'red'
            marker = '^' if event_directions[i] > 0 else 'v'
            ax.scatter(event_dates[i], event_prices[i], color=color, s=100, marker=marker, zorder=5)
            
            # Add directional arrows
            ax.annotate('',
                        xy=(event_dates[i], event_prices[i]),
                        xytext=(event_dates[i-1], event_prices[i-1]),
                        arrowprops=dict(facecolor=color, edgecolor=color, shrink=0.05, width=2, headwidth=8),
                        zorder=4)

            # Annotate with DC
            ax.annotate('DC', (event_dates[i], event_prices[i]), xytext=(0, 10),
                        textcoords='offset points', ha='center', va='bottom',
                        fontsize=12, color=color,
                        bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.6))

        elif event_types[i] == 'OS':
            color = 'orange'
            ax.scatter(event_dates[i], event_prices[i], color=color, s=100, marker='o', zorder=5)

            # Annotate with OS
            ax.annotate('OS', (event_dates[i], event_prices[i]), xytext=(0, -10),
                        textcoords='offset points', ha='center', va='top',
                        fontsize=12, color=color,
                        bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.6))

    # Set axis labels and legend
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price', fontsize=12)
    ax.legend(['Close Price'], loc='best', fontsize=12)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.show()

# Prompt the user for the stock symbol and threshold
symbol = input("Enter the stock symbol: ")
threshold = float(input("Enter the directional change threshold (as a decimal, e.g., 0.05 for 5%): "))

start_date = '2024-01-01'
end_date = datetime.today().strftime('%Y-%m-%d')

df = fetch_historical_data(symbol, start_date, end_date)

if df is not None:
    plot_directional_change(df, symbol, threshold)
else:
    print("Could not plot the chart due to data fetching error.")