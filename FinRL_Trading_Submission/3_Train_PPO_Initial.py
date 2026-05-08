import os
import torch
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stockstats import StockDataFrame as Sdf
import config

# ==========================================
# 🚀 STAGE 2: PPO INITIAL TRAINING
# ==========================================

class RiskAwareStockTradingEnv(StockTradingEnv):
    """Custom environment with state normalization and risk-aware rewards."""
    
    def _normalize_state(self, state):
        """Scale inputs for better NN stability."""
        state = list(state)
        sd = self.stock_dim
        state[0] = state[0] / self.initial_amount
        for i in range(1, sd + 1): state[i] = state[i] / 10000.0
        for i in range(sd + 1, 2 * sd + 1): state[i] = state[i] / self.hmax
        for i in range(2 * sd + 1, len(state)): state[i] = np.clip(state[i], -100, 100) / 100.0
        return np.array(state, dtype=np.float32)
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._normalize_state(obs), info
    
    def step(self, actions):
        obs, reward, terminal, truncated, info = super().step(actions)
        # Custom Reward: Sharpe-style returns + Drawdown penalty
        if len(self.asset_memory) >= 2:
            ret = (self.asset_memory[-1] - self.asset_memory[-2]) / self.asset_memory[-2]
            peak = max(self.asset_memory)
            drawdown = (peak - self.asset_memory[-1]) / peak
            self.reward = (ret * 10.0) - (0.5 * drawdown)
        return self._normalize_state(obs), self.reward, terminal, truncated, info

def load_data_from_db():
    """Loads a subset of data for quick PPO training."""
    engine = create_engine(f"sqlite:///{config.DB_NAME}")
    query = f"SELECT * FROM market_data WHERE date BETWEEN '{config.STAGE2_TRAIN_START}' AND '{config.STAGE2_TRAIN_END}' ORDER BY date, tic"
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    
    # Pre-processing for FinRL
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]
    return df

def make_env_factory(df, env_kwargs):
    def _init():
        return RiskAwareStockTradingEnv(df=df, **env_kwargs)
    return _init

def train_ppo_initial():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🚀 STAGE 2.1: INITIAL PPO | Device: {device.upper()}")

    # 1. Load & Process Data
    df = load_data_from_db()
    
    # 2. Env Config
    stock_dim = len(df["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(config.INDICATORS) * stock_dim
    env_kwargs = {
        "hmax": 10,
        "initial_amount": 100000,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [0.001] * stock_dim,
        "sell_cost_pct": [0.001] * stock_dim,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": config.INDICATORS,
        "action_space": stock_dim,
        "reward_scaling": 1e-4,
    }

    # 3. Environment Parallelization
    num_envs = 8
    env_fns = [make_env_factory(df, env_kwargs) for _ in range(num_envs)]
    vec_env = VecMonitor(SubprocVecEnv(env_fns))

    # 4. Agent Configuration
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate = 3e-4,
        n_steps       = 1024, 
        batch_size    = 4096,            
        ent_coef      = 0.001,           
        verbose       = 1,
        device        = device,
        tensorboard_log=f"{config.LOG_DIR}/tensorboard_ppo/"
    )

    # 5. Training
    ckpt_cb = CheckpointCallback(save_freq=5000, save_path=f"{config.LOG_DIR}/ppo_checkpoints/", name_prefix="ppo_initial")
    
    print("\n📈 Starting PPO Initial Training (Target: 30,000 steps)...")
    try:
        model.learn(total_timesteps=30000, callback=ckpt_cb)
        model.save(f"{config.TRAINED_MODEL_DIR}/PPO_Initial_Model")
        print("\n🎉 SUCCESS: Initial PPO model saved.")
    except Exception as e:
        print(f"\n❌ Training interrupted: {e}")
    finally:
        vec_env.close()

if __name__ == "__main__":
    train_ppo_initial()
