"""Quick diagnostic: test whether the env can execute trades at all."""
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from stockstats import StockDataFrame as Sdf
from joblib import Parallel, delayed
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

# Load a small slice
engine = create_engine("sqlite:///market_data.db")
df = pd.read_sql(
    "SELECT date, tic, open, high, low, close, volume "
    "FROM market_data "
    "WHERE date BETWEEN '2025-01-01' AND '2025-01-31' "
    "ORDER BY date, tic",
    engine
)
df["date"] = pd.to_datetime(df["date"])
engine.dispose()

# Downsample
def resample_group(group):
    return group.set_index('date').resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum'
    }).dropna()

df = df.groupby('tic').apply(resample_group).reset_index()

# Clean
full_index = pd.MultiIndex.from_product(
    [sorted(df["date"].unique()), sorted(df["tic"].unique())],
    names=["date", "tic"],
)
df = (df.set_index(["date", "tic"]).reindex(full_index)
      .groupby(level="tic").ffill().bfill().reset_index())
df = df.fillna(0)

# Indicators
INDICATORS = ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"]

def compute_ind(tic, grp):
    try:
        stock = Sdf.retype(grp.copy())
        for ind in INDICATORS:
            _ = stock[ind]
        out = pd.DataFrame(stock)
        if "date" not in out.columns:
            out = out.reset_index()
        out["tic"] = tic
        return out[["date", "open", "high", "low", "close", "volume", "tic"] + INDICATORS]
    except Exception:
        return pd.DataFrame()

results = Parallel(n_jobs=4)(delayed(compute_ind)(t, df[df.tic == t]) for t in df.tic.unique())
df = pd.concat([r for r in results if not r.empty], ignore_index=True)
df = df.sort_values(["date", "tic"]).reset_index(drop=True)
df = df.replace([np.inf, -np.inf], 0).ffill().bfill().fillna(0)
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].astype(np.float32)
df.index = df["date"].factorize()[0]

stock_dim = len(df.tic.unique())
state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim

env_kwargs = {
    "hmax": 10,
    "initial_amount": 100_000,
    "num_stock_shares": [0] * stock_dim,
    "buy_cost_pct": [0.001] * stock_dim,
    "sell_cost_pct": [0.001] * stock_dim,
    "state_space": state_space,
    "stock_dim": stock_dim,
    "tech_indicator_list": INDICATORS,
    "action_space": stock_dim,
    "reward_scaling": 1e-4,
}

print(f"Stock dimension: {stock_dim}")
print(f"Total timesteps in env: {len(df.index.unique())}")

# Show prices
env_check = StockTradingEnv(df=df, **env_kwargs)
obs_check, _ = env_check.reset()
prices = obs_check[1:stock_dim+1]
print(f"\nStock prices (first 10): {[f'{p:.0f}' for p in prices[:10]]}")
print(f"Min price: {min(prices):.2f}, Max price: {max(prices):.2f}, Mean: {np.mean(prices):.2f}")

# Test 1: Random actions
print("\n" + "=" * 60)
print("TEST 1: Random actions (uniform -1 to 1)")
print("=" * 60)
env = StockTradingEnv(df=df, **env_kwargs)
obs, _ = env.reset()
for s in range(50):
    action = np.random.uniform(-1, 1, size=stock_dim).astype(np.float32)
    obs, reward, done, trunc, info = env.step(action)
    if done:
        break
print(f"Trades after 50 random steps: {env.trades}")
print(f"Portfolio value: ${env.asset_memory[-1]:,.2f}")
print(f"Cash remaining: ${env.state[0]:,.2f}")

# Test 2: All-buy max  
print("\n" + "=" * 60)
print("TEST 2: All-buy actions (+1.0)")
print("=" * 60)
env2 = StockTradingEnv(df=df, **env_kwargs)
obs2, _ = env2.reset()
for s in range(50):
    action = np.ones(stock_dim, dtype=np.float32)
    obs2, reward, done, trunc, info = env2.step(action)
    if done:
        break
print(f"Trades after 50 buy-only steps: {env2.trades}")
print(f"Portfolio value: ${env2.asset_memory[-1]:,.2f}")
print(f"Cash remaining: ${env2.state[0]:,.2f}")
shares = env2.state[stock_dim+1:2*stock_dim+1]
print(f"Total shares held: {sum(shares):.0f}")

# Test 3: Alternating buy then sell
print("\n" + "=" * 60)
print("TEST 3: Buy first 25 steps, sell next 25")
print("=" * 60)
env3 = StockTradingEnv(df=df, **env_kwargs)
obs3, _ = env3.reset()
for s in range(50):
    if s < 25:
        action = np.ones(stock_dim, dtype=np.float32) * 0.5  # moderate buy
    else:
        action = np.ones(stock_dim, dtype=np.float32) * -0.5  # moderate sell
    obs3, reward, done, trunc, info = env3.step(action)
    if done:
        break
print(f"Trades after 50 steps: {env3.trades}")
print(f"Portfolio value: ${env3.asset_memory[-1]:,.2f}")
print(f"Cash remaining: ${env3.state[0]:,.2f}")

sys.stdout.flush()
