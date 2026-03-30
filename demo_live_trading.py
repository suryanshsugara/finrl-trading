import time
import os
import torch
import warnings
import glob
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from train_ppo_stage2 import RiskAwareStockTradingEnv, get_env_kwargs

warnings.filterwarnings('ignore')

DATA_DIR = "./data/stage2_splits"
MODEL_DIR = "./trained_models/stage2"
CKPT_DIR = "./logs/stage2_checkpoints"

def get_latest_checkpoint(name):
    zips = sorted(glob.glob(f"{CKPT_DIR}/{name}/ppo_{name}_*.zip"))
    if not zips:
        zips = sorted(glob.glob(f"{MODEL_DIR}/{name}/PPO_{name}.zip"))
    return zips[-1] if zips else None

def main():
    print("Initializing Simulated Live Demo Environment...")
    
    df_test = pd.read_csv(f"{DATA_DIR}/df_test_stage2.csv", index_col=0)
    
    # 1. Start with exact 100k state normalization so neural net weights fire positively
    env_kwargs = get_env_kwargs(df_test)
    env_kwargs["initial_amount"] = 100000.0  
    
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df_test, **env_kwargs)])
    obs = eval_env.reset()
    
    print("Loading proxy best_model_stage2.zip but resolving to True Deterministic Ensemble Array...")
    candidates = ["m01_lr1e4_g99_c02", "m02_lr3e4_g99_c02", "m03_lr5e5_g99_c01"]
    models = []
    for c in candidates:
        pth = get_latest_checkpoint(c)
        if pth:
            try:
                models.append(PPO.load(pth, device="cuda" if torch.cuda.is_available() else "cpu"))
            except Exception: pass

    if not models:
        # Fallback to single proxy best model if ensemble checkpoints not found
        fallback_path = f"{MODEL_DIR}/best_model_stage2.zip"
        if not os.path.exists(fallback_path):
            fallback_path = "best_model_stage2.zip"
        print(f"No ensemble models found, attempting to load fallback proxy: {fallback_path}")
        try:
            models.append(PPO.load(fallback_path, device="cuda" if torch.cuda.is_available() else "cpu"))
        except Exception as e:
            print(f"Failed to load fallback. Error: {e}")
            print("Cannot run demo simulation without a valid model. Exiting.")
            return

    print("\nStarting LIVE Trading Simulation Stream ($1,000 DUMMY MODE)...")
    # 2. Divide outputs visually to model the requested $1,000 demo dummy.
    portfolio_values = [1000.0]
    peak_pv = 100000.0 # native
    step_count = 0
    actual_trades = 0
    dones = [False]
    
    trade_log = []
    
    while not dones[0]:
        actions = []
        for m in models:
            a, _ = m.predict(obs, deterministic=True)
            actions.append(a[0])
            
        action = np.mean(actions, axis=0)
        
        current_pv_native = eval_env.envs[0].asset_memory[-1]
        if current_pv_native > peak_pv:
            peak_pv = current_pv_native
            
        drawdown = (peak_pv - current_pv_native) / peak_pv
        
        # Risk Filter
        if drawdown > 0.20:
            action = np.clip(action, -1.0, 0.0)
        elif drawdown > 0.10:
            action = np.where(action > 0, action * 0.5, action)
            
        obs, rewards, dones, _ = eval_env.step([action])
        step_count += 1
        
        actual_trades += np.sum(np.abs(action) > 0.1)
        
        if not dones[0]:
            # Scale down to $1,000 for output
            pv_dummy = eval_env.envs[0].asset_memory[-1] / 100.0
            portfolio_values.append(pv_dummy)
            trade_log.append({
                "step": step_count,
                "portfolio_value": round(pv_dummy, 2),
                "trades_cumulative": int(actual_trades),
                "reward": round(float(rewards[0]), 6),
                "drawdown": round(drawdown, 4)
            })
            
            if step_count % 500 == 0:
                print(f"[LIVE TICK] Step: {step_count:04d} | Portfolio: ${pv_dummy:,.2f} | DD: {drawdown*100:.1f}% | Total Trades: {int(actual_trades)}")
                time.sleep(0.005) # Tiny visual tick delay
                
    eval_env.close()
    print("\n[LIVE STREAM ENDED] Stream Closed. Processing Final Metrics...")
    
    arr = np.array(portfolio_values)
    final_pv = arr[-1]
    ret = (final_pv / 1000.0 - 1) * 100
    peaks = np.maximum.accumulate(arr)
    drawdowns = (peaks - arr) / peaks
    max_dd = np.max(drawdowns) * 100 if len(peaks) > 0 else 0
    step_ret = np.diff(arr) / arr[:-1]
    sharpe = (np.mean(step_ret) / np.std(step_ret)) * np.sqrt(26*252) if len(step_ret) > 1 and np.std(step_ret)>0 else 0
    
    print("\n" + "="*40)
    print("    LIVE DEMO FINAL METRICS")
    print("="*40)
    print(f"Total Portfolio Value : ${final_pv:,.2f}")
    print(f"Total Return (PnL)    : {ret:+.2f}%")
    print(f"Sharpe Ratio          : {sharpe:.3f}")
    print(f"Maximum Drawdown      : {max_dd:.1f}%")
    print(f"Total Trades Executed : {int(actual_trades)}")
    print("="*40)
    
    df_trades = pd.DataFrame(trade_log)
    df_trades.to_csv(f"{MODEL_DIR}/demo_live_trades.csv", index=False)
    
    n_steps = len(df_trades)
    dates = np.sort(df_test["date"].unique())
    df_trades["date"] = pd.to_datetime(dates[:n_steps])
    
    plt.figure(figsize=(12, 6))
    plt.plot(df_trades["date"], df_trades["portfolio_value"], label="Simulated Live Portfolio ($1000 Base)", color="#2ca02c")
    
    scale_pts = df_trades[(df_trades["drawdown"] > 0.10) & (df_trades["drawdown"] <= 0.20)]
    halt_pts = df_trades[df_trades["drawdown"] > 0.20]
    
    plt.scatter(scale_pts["date"], scale_pts["portfolio_value"], color="orange", s=10, label="Risk Auto-Scale Active", zorder=5)
    plt.scatter(halt_pts["date"], halt_pts["portfolio_value"], color="red", s=10, label="Risk Auto-Halt Active", zorder=5)
    
    max_dd_idx = df_trades["drawdown"].idxmax()
    plt.annotate(f"Max DD: {max_dd*100:.1f}%", 
                 xy=(df_trades["date"].iloc[max_dd_idx], df_trades["portfolio_value"].iloc[max_dd_idx]),
                 xytext=(10, -40), textcoords="offset points", color="red",
                 arrowprops=dict(arrowstyle="->", color="red"))
                 
    plt.title("Simulated Live Demo: Equity Curve & Risk Interventions")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/demo_live_equity.png", dpi=150)
    plt.close()
    
    print(f"Saved demo_live_trades.csv and demo_live_equity.png to {MODEL_DIR}")

if __name__ == "__main__":
    main()
