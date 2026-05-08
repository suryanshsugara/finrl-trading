# =========================================================
# 📊 FINRL NATIVE + PPO — 15-MIN DOWNSAMPLED BACKTEST
# =========================================================

import os
import time
import warnings
import pandas as pd
import numpy as np
import torch
from sqlalchemy import create_engine
from joblib import Parallel, delayed
from tqdm import tqdm
from stockstats import StockDataFrame as Sdf

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

class RiskAwareStockTradingEnv(StockTradingEnv):
    def step(self, actions):
        prev_trades = getattr(self, "trades", 0)
        
        obs, reward, terminal, truncated, info = super().step(actions)
        
        trades_this_step = getattr(self, "trades", 0) - prev_trades
        
        if len(self.asset_memory) >= 2:
            pnl = self.asset_memory[-1] - self.asset_memory[-2]
        else:
            pnl = 0
            
        if len(self.asset_memory) > 0:
            peak = max(self.asset_memory)
            drawdown = peak - self.asset_memory[-1]
        else:
            drawdown = 0
        
        raw_reward = pnl - 0.1 * drawdown - 0.01 * trades_this_step
        
        if len(self.rewards_memory) > 0:
            self.rewards_memory[-1] = raw_reward
        self.reward = raw_reward * self.reward_scaling
        
        return obs, self.reward, terminal, truncated, info
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1️⃣ CONFIGURATION
# =========================================================

DATA_PATH   = "market_data.db"
MODEL_PATH  = "./trained_models/PPO_finrl_official_multiprocess.zip"

TEST_START  = "2026-01-01"
TEST_END    = "2026-02-15"

INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30",
    "cci_30", "dx_30", "close_30_sma", "close_60_sma",
]

N_JOBS = 12 
BATCH_SIZE = 500  # Save to CSV every 500 steps

# =========================================================
# 2️⃣ DATA PREPARATION & DOWNSAMPLING
# =========================================================

def load_test_data() -> pd.DataFrame:
    print(f">>> Loading 1-Minute Data from {TEST_START} to {TEST_END}...")
    engine = create_engine(f"sqlite:///{DATA_PATH}")
    query = f"""
        SELECT date, tic, open, high, low, close, volume
        FROM market_data
        WHERE date BETWEEN '{TEST_START}' AND '{TEST_END}'
        ORDER BY date, tic
    """
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    engine.dispose()
    return df

def downsample_data(df: pd.DataFrame, freq='15min') -> pd.DataFrame:
    print(f">>> Compressing 1-minute data into {freq} candles...")
    
    def resample_group(group):
        return group.set_index('date').resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
    
    df_resampled = df.groupby('tic').apply(resample_group).reset_index()
    return df_resampled

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print(">>> Alignment & Gap Filling...")
    full_index = pd.MultiIndex.from_product(
        [sorted(df["date"].unique()), sorted(df["tic"].unique())],
        names=["date", "tic"],
    )
    df = (df.set_index(["date", "tic"]).reindex(full_index)
          .groupby(level="tic").ffill().bfill().reset_index())
    return df.fillna(0)

def _compute_indicators(ticker: str, group: pd.DataFrame) -> pd.DataFrame:
    try:
        stock = Sdf.retype(group.copy())
        for ind in INDICATORS: _ = stock[ind]
        out = pd.DataFrame(stock).reset_index()
        out["tic"] = ticker
        cols = ["date", "open", "high", "low", "close", "volume", "tic"] + INDICATORS
        return out[cols]
    except Exception:
        return pd.DataFrame()

def preprocess_test_data() -> pd.DataFrame:
    df = load_test_data()
    if df.empty:
        raise ValueError(f"No data found in database for range {TEST_START} to {TEST_END}.")
    
    df = downsample_data(df, freq='15min')
    df = clean_data(df)
    
    print(f">>> Computing Indicators via {N_JOBS} Workers...")
    tickers = df["tic"].unique()
    results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_compute_indicators)(tic, df[df["tic"] == tic]) for tic in tickers
    )
    df = pd.concat([r for r in results if not r.empty], ignore_index=True)
    
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]
    return df

# =========================================================
# 3️⃣ BACKTESTING EXECUTION
# =========================================================

def run_backtest():
    print(f"\n{'='*50}\nSTARTING BACKTEST (15-MIN TURBO MODE)\n{'='*50}")
    
    # 1. Prepare Data
    df = preprocess_test_data()
    unique_dates = df["date"].unique()
    stock_dim = len(df["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim
    
    print(f"Data Points: {len(df)} | Tickers: {stock_dim} | State Space: {state_space}")

    # 2. Setup Environment
    env_kwargs = {
        "hmax": 100,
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
    
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])

    # 3. Load Model & Validate Shape
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        
    print(f">>> Loading PPO Model...")
    model = PPO.load(MODEL_PATH)
    
    # Quick sanity check on observation space
    model_obs_shape = model.observation_space.shape[0]
    if model_obs_shape != state_space:
        raise ValueError(f"CRITICAL ERROR: Model expects {model_obs_shape} features, "
                         f"but environment provides {state_space}. Check INDICATORS or TICKER count.")

    # 4. Prediction Loop
    print(">>> Running agent predictions...")
    obs = eval_env.reset()
    dones = [False]
    
    os.makedirs("./backtest_results", exist_ok=True)
    csv_path = "./backtest_results/portfolio_value_live.csv"
    
    with open(csv_path, "w") as f:
        f.write("date,total_asset\n")

    step_count = 0
    current_asset = env_kwargs["initial_amount"]
    buffer = []
    
    t0 = time.time()
    
    # Use tqdm for a visual progress bar with ETA
    pbar = tqdm(total=len(unique_dates), desc="Step Progression", unit="step")

    while not dones[0]:
        action, _states = model.predict(obs, deterministic=True) 
        obs, rewards, dones, info = eval_env.step(action)
        
        # Extract asset value from the FinRL environment memory
        actual_env = eval_env.envs[0]
        if len(actual_env.asset_memory) > 0:
            current_asset = actual_env.asset_memory[-1]
        
        current_date = unique_dates[step_count] if step_count < len(unique_dates) else "END"
        buffer.append(f"{current_date},{current_asset}\n")
        
        # Periodic Batch Logging
        if step_count > 0 and step_count % BATCH_SIZE == 0:
            with open(csv_path, "a") as f:
                f.writelines(buffer)
            buffer.clear()
                
        step_count += 1
        pbar.update(1)

    pbar.close()

    # Final write for remaining buffer
    if buffer:
        with open(csv_path, "a") as f:
            f.writelines(buffer)

    # 5. Summary
    total_time = time.time() - t0
    total_return = ((current_asset / env_kwargs["initial_amount"]) - 1) * 100

    actual_env = eval_env.envs[0]
    asset_history = actual_env.asset_memory
    if len(asset_history) > 0:
        peak = max(asset_history)
        max_drawdown = peak - current_asset
        max_drawdown_pct = (max_drawdown / peak) * 100 if peak > 0 else 0
    else:
        max_drawdown = 0
        max_drawdown_pct = 0
        
    total_trades = getattr(actual_env, "trades", 0)

    print(f"\n{'='*50}\nBACKTEST COMPLETE\n{'='*50}")
    print(f"Time Taken:     {total_time:.2f} seconds")
    print(f"Final Value:    ${current_asset:,.2f}")
    print(f"Total Return:   {total_return:.2f}%")
    print(f"Max Drawdown:   ${max_drawdown:,.2f} ({max_drawdown_pct:.2f}%)")
    print(f"Total Trades:   {total_trades}")
    print(f"Result Path:    {csv_path}")

if __name__ == "__main__":
    run_backtest()