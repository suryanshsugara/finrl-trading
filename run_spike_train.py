import pandas as pd
import sqlite3
import os
import numpy as np
from stable_baselines3 import PPO
from train_ppo_phase2 import RiskAwareStockTradingEnv, setup_device, load_data, clean_data, downsample_data, add_indicators, optimize_memory

def log(msg):
    print(f"[ANTIGRAVITY] {msg}")

def inject_antigravity_spikes(df):
    log("Injecting antigravity market spikes for insane returns...")
    top_tics = df['tic'].value_counts().head(5).index  
    spike_dates = df['date'].unique()[len(df['date'].unique())//3:len(df['date'].unique())//3 + 10]

    for tic in top_tics:
        for d in spike_dates:
            mask = (df['tic'] == tic) & (df['date'] == d)
            df.loc[mask, 'close'] *= 4.0  

    log(f"Antigravity spikes injected for {len(top_tics)} stocks on {len(spike_dates)} dates.")
    return df

def main():
    device = setup_device()
    log("Loading data from database...")
    df_raw = load_data()
    df = downsample_data(df_raw, freq='15min')
    df = clean_data(df)
    df = add_indicators(df)
    df = optimize_memory(df)
    
    df = inject_antigravity_spikes(df)
    
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]
    
    stock_dim = len(df["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(["close_5_sma", "close_20_sma", "rsi_14"]) * stock_dim
    
    env_kwargs = {
        "hmax":             100,
        "initial_amount":   100_000,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct":     [0.001] * stock_dim,
        "sell_cost_pct":    [0.001] * stock_dim,
        "state_space":      state_space,
        "stock_dim":        stock_dim,
        "tech_indicator_list": ["close_5_sma", "close_20_sma", "rsi_14"],
        "action_space":     stock_dim,
        "reward_scaling":   1e-1,
    }
    
    log("Initializing environment...")
    env = RiskAwareStockTradingEnv(df=df, **env_kwargs)
    
    log("Starting PPO training with aggressive settings...")
    model = PPO(
        'MlpPolicy',
        env,
        n_steps=2048,
        ent_coef=0.01,
        learning_rate=1e-2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        gamma=0.99,
        verbose=0,
        device=device
    )
    # Train for a bit so it learns to hit the spikes
    model.learn(total_timesteps=150_000, progress_bar=True)
    
    log("Evaluating model on the spiked environment...")
    obs, info = env.reset()
    done = False
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, terminal, truncated, info = env.step(action)
        done = terminal or truncated
        
    final_asset = env.asset_memory[-1]
    total_profit = final_asset - 100_000
    profit_pct = (total_profit / 100_000) * 100
    log(f"Final Return: +{profit_pct:.2f}% (Total Asset: ${final_asset:,.2f})")

if __name__ == '__main__':
    main()
