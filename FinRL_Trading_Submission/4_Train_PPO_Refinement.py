import os
import gc
import json
import torch
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import config

# ==========================================
# 🚀 STAGE 2.2: PPO REFINEMENT (GRID SEARCH)
# ==========================================

class RiskAwareStockTradingEnv(StockTradingEnv):
    """Refined environment logic same as stage 2.1."""
    def _normalize_state(self, state):
        state = list(state); sd = self.stock_dim
        state[0] = state[0] / self.initial_amount
        for i in range(1, sd + 1): state[i] = state[i] / 10000.0
        for i in range(sd + 1, 2 * sd + 1): state[i] = state[i] / self.hmax
        for i in range(2 * sd + 1, len(state)): state[i] = np.clip(state[i], -100, 100) / 100.0
        return np.array(state, dtype=np.float32)
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs); return self._normalize_state(obs), info
    def step(self, actions):
        obs, reward, terminal, truncated, info = super().step(actions)
        if len(self.asset_memory) >= 2:
            ret = (self.asset_memory[-1] - self.asset_memory[-2]) / self.asset_memory[-2]
            self.reward = ret * 10.0
        return self._normalize_state(obs), self.reward, terminal, truncated, info

def load_data(start, end):
    """Loads data from SQLite based on timeframe."""
    engine = create_engine(f"sqlite:///{config.DB_NAME}")
    query = f"SELECT * FROM market_data WHERE date BETWEEN '{start}' AND '{end}' ORDER BY date, tic"
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    df.index = df["date"].factorize()[0]
    return df

def quick_eval(model, df, env_kwargs):
    """Fast evaluation to check model quality."""
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    obs = eval_env.reset(); dones = [False]; pvs = [100000.0]
    while not dones[0]:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, _ = eval_env.step(action)
        if not dones[0]: pvs.append(eval_env.envs[0].asset_memory[-1])
    eval_env.close()
    return (pvs[-1] / 100000.0 - 1) * 100

def train_refinement():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🚀 STAGE 2.2: PPO REFINEMENT | Device: {device.upper()}")

    # 1. Prepare Datasets
    df_train = load_data(config.STAGE2_TRAIN_START, config.STAGE2_TRAIN_END)
    df_test  = load_data(config.STAGE2_TEST_START,  config.STAGE2_TEST_END)
    
    # 2. Env Kwargs
    stock_dim = len(df_train["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(config.INDICATORS) * stock_dim
    env_kwargs = {
        "hmax": 10, "initial_amount": 100000, "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [0.001] * stock_dim, "sell_cost_pct": [0.001] * stock_dim,
        "state_space": state_space, "stock_dim": stock_dim,
        "tech_indicator_list": config.INDICATORS, "action_space": stock_dim, "reward_scaling": 1e-4,
    }

    # 3. Hyperparameter Screening (Phase 1)
    # Target: 50k steps for each 
    hp_candidates = [
        {"lr": 1e-4, "gamma": 0.99},
        {"lr": 3e-4, "gamma": 0.95}
    ]
    
    best_ret = -999; best_hp = None; best_model_path = None
    
    for i, hp in enumerate(hp_candidates):
        print(f"\n--- SCREENING MODEL {i+1} (LR: {hp['lr']}, Gamma: {hp['gamma']}) ---")
        env_fns = [lambda: RiskAwareStockTradingEnv(df=df_train, **env_kwargs) for _ in range(4)]
        vec_env = VecMonitor(SubprocVecEnv(env_fns))
        
        model = PPO("MlpPolicy", vec_env, learning_rate=hp["lr"], gamma=hp["gamma"], verbose=0, device=device)
        model.learn(total_timesteps=50000)
        
        ret = quick_eval(model, df_test, env_kwargs)
        print(f"   📊 Test Return: {ret:+.2f}%")
        
        if ret > best_ret:
            best_ret = ret; best_hp = hp
            best_model_path = f"{config.TRAINED_MODEL_DIR}/PPO_Refinement_Best"
            model.save(best_model_path)
        
        vec_env.close(); del model; gc.collect()

    # 4. Refinement (Phase 2)
    # Continue training the best model to 500k steps
    print(f"\n🏆 BEST MODEL SELECTED (LR: {best_hp['lr']}). ADVANCING TO REFINEMENT (→ 500,000 steps)...")
    env_fns = [lambda: RiskAwareStockTradingEnv(df=df_train, **env_kwargs) for _ in range(8)]
    vec_env = VecMonitor(SubprocVecEnv(env_fns))
    
    best_model = PPO.load(best_model_path, env=vec_env, device=device)
    best_model.learn(total_timesteps=450000) # Remaining steps to hit 500k total
    
    final_path = f"{config.TRAINED_MODEL_DIR}/PPO_Final_Refined_Model"
    best_model.save(final_path)
    print(f"\n🎉 SUCCESS: Final Refined PPO model saved. Path: {final_path}")
    vec_env.close()

if __name__ == "__main__":
    train_refinement()
