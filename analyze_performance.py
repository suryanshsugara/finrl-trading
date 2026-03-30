import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 📊 FINRL PORTFOLIO ANALYTICS
# ==========================================

file_path = "./backtest_results/portfolio_value_live.csv"

if not os.path.exists(file_path):
    print(f"Error: {file_path} not found. Ensure the backtest is complete.")
    exit()

print(">>> Loading portfolio data...")
df = pd.read_csv(file_path)
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# --- 1. Calculate Core Metrics ---
initial_capital = df['total_asset'].iloc[0]
final_capital = df['total_asset'].iloc[-1]
total_return_pct = ((final_capital - initial_capital) / initial_capital) * 100

# Calculate Daily Returns (assuming roughly 26 15-min candles per trading day)
df['returns'] = df['total_asset'].pct_change()

# Calculate Annualized Sharpe Ratio 
# (Risk-free rate assumed 0% for simplicity. 252 trading days * 26 candles = 6552 periods/year)
periods_per_year = 252 * 26 
sharpe_ratio = (df['returns'].mean() / df['returns'].std()) * np.sqrt(periods_per_year)

# Calculate Max Drawdown
roll_max = df['total_asset'].cummax()
drawdown = df['total_asset'] / roll_max - 1.0
max_drawdown_pct = drawdown.min() * 100

# --- 2. Print Summary ---
print("\n" + "="*40)
print(" 📈 BACKTEST PERFORMANCE SUMMARY")
print("="*40)
print(f"Initial Capital:  ${initial_capital:,.2f}")
print(f"Final Capital:    ${final_capital:,.2f}")
print(f"Total Return:     {total_return_pct:.2f}%")
print(f"Sharpe Ratio:     {sharpe_ratio:.2f} (Target > 1.0)")
print(f"Max Drawdown:     {max_drawdown_pct:.2f}%")
print("="*40 + "\n")



# --- 3. Plot the Equity Curve ---
plt.figure(figsize=(14, 7))
plt.plot(df.index, df['total_asset'], color='#2ca02c', linewidth=1.5, label='PPO Portfolio Value')

# Formatting the chart
plt.axhline(y=initial_capital, color='red', linestyle='--', alpha=0.7, label='Starting Capital ($100k)')
plt.fill_between(df.index, df['total_asset'], initial_capital, where=(df['total_asset'] > initial_capital), facecolor='green', alpha=0.1)
plt.fill_between(df.index, df['total_asset'], initial_capital, where=(df['total_asset'] < initial_capital), facecolor='red', alpha=0.1)

plt.title(f"PPO Agent Performance (Return: {total_return_pct:.2f}% | Sharpe: {sharpe_ratio:.2f})", fontsize=16, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Total Portfolio Asset Value ($)", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(loc="upper left", fontsize=12)

# Save and show
output_image = "./backtest_results/equity_curve.png"
plt.savefig(output_image, bbox_inches='tight', dpi=300)
print(f">>> Graph successfully saved to {output_image}")

plt.show()