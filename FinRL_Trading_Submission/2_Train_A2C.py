import os
import pandas as pd
import numpy as np
import torch
from stockstats import StockDataFrame as Sdf
from finrl.meta.preprocessor.preprocessors import data_split
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback
import config

# ==========================================
# 🚀 STAGE 1: A2C TRAINING PIPELINE
# ==========================================

def clean_and_fill_data(df):
    """Align dates and tickers to ensure no missing data."""
    unique_dates = df.date.unique()
    unique_tics = df.tic.unique()
    full_idx = pd.MultiIndex.from_product([unique_dates, unique_tics], names=['date', 'tic'])
    df = df.set_index(['date', 'tic']).reindex(full_idx)
    df = df.ffill().bfill().reset_index()
    return df

def feature_engineering(df):
    """Calculates all technical indicators configured in config.py."""
    processed_dfs = []
    for ticker in df['tic'].unique():
        temp_df = df[df['tic'] == ticker].copy()
        stock_df = Sdf.retype(temp_df.copy())
        for indicator in config.INDICATORS:
            _ = stock_df[indicator]
        temp_df = pd.DataFrame(stock_df)
        if 'date' not in temp_df.columns:
            temp_df = temp_df.reset_index()
        temp_df['tic'] = ticker
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'tic'] + config.INDICATORS
        temp_df = temp_df[required_cols]
        processed_dfs.append(temp_df)
    final_df = pd.concat(processed_dfs, ignore_index=True)
    return final_df.sort_values(by=['date', 'tic']).reset_index(drop=True)

def make_env_factory(df, env_kwargs, seed=0):
    """Factory for creating parallel environments."""
    def _init():
        env = StockTradingEnv(df=df, **env_kwargs)
        return env
    set_random_seed(seed)
    return _init

def train_a2c():
    """Main training function for A2C agent."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🚀 HARDWARE: {device.upper()} | Timeline: {config.STAGE1_START} to {config.STAGE1_END}")

    # 1. Load Data (Assumes merged CSV or DB exists)
    # Using the merged CSV for this stage for simplicity
    df = pd.read_csv('merged_sorted_by_company.csv')
    processed = feature_engineering(clean_and_fill_data(df))
    processed = processed.fillna(0).replace(np.inf, 0)
    processed.index = processed.date.factorize()[0]
    train_df = data_split(processed, config.STAGE1_START, config.STAGE1_END)
    
    # 2. Env Config
    stock_dimension = len(train_df.tic.unique())
    state_space = 1 + 2*stock_dimension + len(config.INDICATORS)*stock_dimension
    env_kwargs = {
        "hmax": 100, 
        "initial_amount": 100000, 
        "num_stock_shares": [0] * stock_dimension,
        "buy_cost_pct": [0.001] * stock_dimension,
        "sell_cost_pct": [0.001] * stock_dimension,
        "state_space": state_space, 
        "stock_dim": stock_dimension,
        "tech_indicator_list": config.INDICATORS, 
        "action_space": stock_dimension,
        "reward_scaling": 1e-4
    }

    # 3. Parallelization
    num_cpu = 4
    e_train_gym = SubprocVecEnv([make_env_factory(train_df, env_kwargs, i) for i in range(num_cpu)])

    # 4. Agent & Training
    os.makedirs(config.LOG_DIR, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=config.LOG_DIR, name_prefix='A2C_checkpoint')

    model_a2c = A2C(
        "MlpPolicy", 
        e_train_gym, 
        n_steps=64,       
        ent_coef=0.01,    
        learning_rate=0.0007,
        verbose=1, 
        device=device,
        tensorboard_log=f"{config.LOG_DIR}/tensorboard_a2c/"
    )
    
    print(f"\n📈 Starting A2C Training (Target: 200,000 steps)...")
    try:
        model_a2c.learn(total_timesteps=200000, callback=checkpoint_callback)
        os.makedirs(config.TRAINED_MODEL_DIR, exist_ok=True)
        model_a2c.save(f"{config.TRAINED_MODEL_DIR}/A2C_Final_Model")
        print("\n🎉 SUCCESS: Final A2C model saved.")
    except Exception as e:
        print(f"\n❌ Training interrupted: {e}")
    finally:
        e_train_gym.close()

if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    train_a2c()
