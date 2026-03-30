import pandas as pd
import numpy as np
import os
import torch
from stockstats import StockDataFrame as Sdf
from finrl.meta.preprocessor.preprocessors import data_split
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_PATH = 'merged_sorted_by_company.csv'
TRAIN_START = '2021-01-13'
TRAIN_END   = '2026-01-13'  # UPDATED TO YOUR LATEST DATA DATE
INDICATORS = ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"]

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def clean_and_fill_data(df):
    print('\n🧹 Cleaning "Ragged" Data...')
    unique_dates = df.date.unique()
    unique_tics = df.tic.unique()
    full_idx = pd.MultiIndex.from_product([unique_dates, unique_tics], names=['date', 'tic'])
    df = df.set_index(['date', 'tic']).reindex(full_idx)
    df = df.ffill().bfill().reset_index()
    print(f"✅ Data Homogenized. Total Rows: {len(df)}")
    return df

def custom_feature_engineering(df, indicators):
    print("\n🛠 Calculating Technical Indicators...")
    processed_dfs = []
    for ticker in df['tic'].unique():
        temp_df = df[df['tic'] == ticker].copy()
        stock_df = Sdf.retype(temp_df.copy())
        for indicator in indicators:
            _ = stock_df[indicator]
        temp_df = pd.DataFrame(stock_df)
        if 'date' not in temp_df.columns:
            temp_df = temp_df.reset_index()
        temp_df['tic'] = ticker
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'tic'] + indicators
        temp_df = temp_df[required_cols]
        processed_dfs.append(temp_df)
    final_df = pd.concat(processed_dfs, ignore_index=True)
    return final_df.sort_values(by=['date', 'tic']).reset_index(drop=True)

def make_env(df, env_kwargs, rank, seed=0):
    """
    FIXED: Removed env.seed() which is deprecated in Gym 0.26+
    The seed is now handled by set_random_seed and env.reset(seed=seed)
    """
    def _init():
        env = StockTradingEnv(df=df, **env_kwargs)
        # Note: In new Gym, we don't call env.seed()
        # Stable Baselines3 handles the seeding of the VecEnv internally
        return env
    set_random_seed(seed)
    return _init

# ==========================================
# 3. MAIN TRAINING ENGINE
# ==========================================
def train_a2c():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: {DATA_PATH} not found!")
        return

    print(f"\n" + "="*50)
    print(f"🚀 HARDWARE: {device.upper()} (RTX 3060) | RAM: 16GB")
    print(f"🌍 TIMELINE: {TRAIN_START} to {TRAIN_END}")
    print("="*50 + "\n")

    # Step 1: Data Preparation
    print("⏳ Loading 751MB Dataset...")
    df = pd.read_csv(DATA_PATH)
    
    # Verification print
    print(f"📅 File Date Range: {df['date'].min()} to {df['date'].max()}")
    
    processed = custom_feature_engineering(clean_and_fill_data(df), INDICATORS)
    processed = processed.fillna(0).replace(np.inf, 0)
    processed.index = processed.date.factorize()[0]
    train_df = data_split(processed, TRAIN_START, TRAIN_END)
    
    # Step 2: Environment Configuration
    stock_dimension = len(train_df.tic.unique())
    state_space = 1 + 2*stock_dimension + len(INDICATORS)*stock_dimension
    env_kwargs = {
        "hmax": 100, 
        "initial_amount": 100000, 
        "num_stock_shares": [0] * stock_dimension,
        "buy_cost_pct": [0.001] * stock_dimension,
        "sell_cost_pct": [0.001] * stock_dimension,
        "state_space": state_space, 
        "stock_dim": stock_dimension,
        "tech_indicator_list": INDICATORS, 
        "action_space": stock_dimension,
        "reward_scaling": 1e-4
    }

    # Step 3: Multiprocessing
    # Windows needs num_cpu to be carefully managed
    num_cpu = 4  # Reduced to 4 for stability on Windows with 751MB data
    print(f"🔥 Launching {num_cpu} Parallel Environments...")
    
    # Use SubprocVecEnv for speed
    e_train_gym = SubprocVecEnv([make_env(train_df, env_kwargs, i) for i in range(num_cpu)])

    # Step 4: Safety & Logging
    os.makedirs("./logs/", exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=10000, 
        save_path='./logs/',
        name_prefix='A2C_checkpoint'
    )

    # Step 5: The Agent
    model_a2c = A2C(
        "MlpPolicy", 
        e_train_gym, 
        n_steps=64,       
        ent_coef=0.01,    
        learning_rate=0.0007,
        verbose=1, 
        device=device,
        tensorboard_log="./tensorboard_logs/"
    )
    
    # Step 6: Learning
    print(f"\n📈 Starting Training (Target: 200,000 steps)...")
    
    try:
        model_a2c.learn(total_timesteps=200000, callback=checkpoint_callback)
        
        # Step 7: Final Save
        os.makedirs("trained_models", exist_ok=True)
        model_a2c.save("trained_models/A2C_final_optimized_2026")
        print("\n🎉 SUCCESS: Training Complete. Final model saved.")
        
    except Exception as e:
        print(f"\n❌ Training interrupted: {e}")
    finally:
        e_train_gym.close()

if __name__ == "__main__":
    # REQUIRED FOR WINDOWS MULTIPROCESSING
    torch.multiprocessing.freeze_support()
    train_a2c()