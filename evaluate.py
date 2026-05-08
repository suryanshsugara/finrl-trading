import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("backtest_results_2026.csv")
df['date'] = pd.to_datetime(df['date'], dayfirst=True)
df = df.sort_values('date')
df.set_index('date', inplace=True)

# Returns
df['daily_return'] = df['account_value'].pct_change()

# Metrics
total_return = df['account_value'].iloc[-1] / df['account_value'].iloc[0] - 1
sharpe = np.sqrt(252) * df['daily_return'].mean() / df['daily_return'].std()

cum_max = df['account_value'].cummax()
drawdown = (df['account_value'] - cum_max) / cum_max
max_drawdown = drawdown.min()

print(f"Total Return: {total_return:.2%}")
print(f"Sharpe Ratio: {sharpe:.2f}")
print(f"Max Drawdown: {max_drawdown:.2%}")

# Plot drawdown
drawdown.plot(title="Drawdown")
plt.show()
