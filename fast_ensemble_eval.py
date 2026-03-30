import os
import glob
import json
import torch
import shutil
import numpy as np
import pandas as pd
import warnings
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from train_stage2 import RiskAwareStockTradingEnv, get_env_kwargs, INDICATORS

warnings.filterwarnings("ignore")

DATA_DIR = "./data/stage2_splits"
CKPT_DIR = "./logs/stage2_checkpoints"
MODEL_DIR = "./trained_models/stage2"

def get_latest_checkpoint(name):
    zips = sorted(glob.glob(f"{CKPT_DIR}/{name}/ppo_{name}_*.zip"))
    if not zips:
        zips = sorted(glob.glob(f"{MODEL_DIR}/{name}/PPO_{name}.zip"))
    return zips[-1] if zips else None

def evaluate_custom(models, df, env_kwargs, model_name, ensemble=False):
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    obs = eval_env.reset()
    
    portfolio_values = [100_000.0]
    trade_log = []
    step_count = 0
    actual_trades = 0
    dones = [False]
    
    peak_pv = 100_000.0
    
    while not dones[0]:
        if ensemble:
            actions = []
            for m in models:
                a, _ = m.predict(obs, deterministic=True)
                actions.append(a[0])
            action = np.mean(actions, axis=0)
        else:
            action, _ = models[0].predict(obs, deterministic=True)
            action = action[0]
            
        current_pv = eval_env.envs[0].asset_memory[-1]
        if current_pv > peak_pv:
            peak_pv = current_pv
            
        drawdown = (peak_pv - current_pv) / peak_pv
        
        # Relaxed Demo Mode filter: scale at 10%, halt at 20%
        if drawdown > 0.20:
            action = np.clip(action, -1.0, 0.0)
        elif drawdown > 0.10:
            action = np.where(action > 0, action * 0.5, action)
            
        obs, rewards, dones, _ = eval_env.step([action])
        step_count += 1
        
        # Explicitly count significant actions mapped to trades
        actual_trades += np.sum(np.abs(action) > 0.1)
        
        if not dones[0]:
            pv = eval_env.envs[0].asset_memory[-1]
            portfolio_values.append(pv)
            trade_log.append({
                "step": step_count,
                "portfolio_value": round(pv, 2),
                "trades_cumulative": int(actual_trades),
                "reward": round(float(rewards[0]), 6),
                "drawdown_filter_active": drawdown > 0.10
            })
            
    eval_env.close()
    
    arr = np.array(portfolio_values)
    final_pv = arr[-1]
    ret = (final_pv / 100_000 - 1) * 100
    peaks = np.maximum.accumulate(arr)
    max_dd_pct = np.max((peaks - arr) / peaks) * 100 if len(peaks) > 0 else 0
    
    step_returns = np.diff(arr) / arr[:-1]
    sharpe = (np.mean(step_returns) / np.std(step_returns)) * np.sqrt(26 * 252) if len(step_returns) > 1 and np.std(step_returns) > 0 else 0.0
    win_rate = np.mean(step_returns > 0) * 100 if len(step_returns) > 0 else 0.0
    
    results = {
        "name": model_name, "split": "TEST",
        "final_pv": round(final_pv, 2),
        "return_pct": round(ret, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 3),
        "win_rate_pct": round(win_rate, 1),
        "trades": int(actual_trades) # properly logged
    }
    
    print(f"{model_name:>25} | Ret: {ret:>6.2f}% | Sharpe: {sharpe:>5.3f} | DD: {max_dd_pct:>5.1f}% | Trades: {int(actual_trades)}")
    return results, trade_log, arr, action

def main():
    print("Loading test data...")
    df_test = pd.read_csv(f"{DATA_DIR}/df_test_stage2.csv", index_col=0)
    env_kwargs = get_env_kwargs(df_test)
    
    candidates = ["m01_lr1e4_g99_c02", "m02_lr3e4_g99_c02", "m03_lr5e5_g99_c01"]
    loaded_models = {}
    for c in candidates:
        path = get_latest_checkpoint(c)
        if path:
            try:
                loaded_models[c] = PPO.load(path, device="cuda" if torch.cuda.is_available() else "cpu")
            except Exception as e:
                pass
                
    if not loaded_models:
        print("No valid models found!")
        return
        
    all_results = []
    
    print("\nEvaluating Individual Models...")
    best_single = None
    best_single_sharpe = -999
    
    for name, model in loaded_models.items():
        res, tlog, arr, _ = evaluate_custom([model], df_test, env_kwargs, name, ensemble=False)
        all_results.append(res)
        if res["sharpe"] > best_single_sharpe:
            best_single = name
            best_single_sharpe = res["sharpe"]
            
        pd.DataFrame(tlog).to_csv(f"{MODEL_DIR}/{name}_trades_filtered.csv", index=False)
            
    print("\nEvaluating Ensemble Model (Demo Mode)...")
    ensemble_res, ens_tlog, ens_arr, actions = evaluate_custom(list(loaded_models.values()), df_test, env_kwargs, "Ensemble_RiskAware", ensemble=True)
    all_results.append(ensemble_res)
    pd.DataFrame(ens_tlog).to_csv(f"{MODEL_DIR}/Ensemble_RiskAware_trades_filtered.csv", index=False)
    
    all_results.sort(key=lambda x: (x["sharpe"], -x["max_dd_pct"]), reverse=True)
    best_model_name = all_results[0]["name"]
    print(f"\n🏆 BEST OVERALL: {best_model_name}")
    
    if best_model_name == "Ensemble_RiskAware":
        best_path = get_latest_checkpoint(best_single)
        shutil.copy(best_path, "./best_model_stage2.zip")
    else:
        best_path = get_latest_checkpoint(best_model_name)
        shutil.copy(best_path, "./best_model_stage2.zip")
        
    with open("model_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if best_model_name == "Ensemble_RiskAware":
            best_arr = ens_arr
        else:
            _, _, best_arr, _ = evaluate_custom([loaded_models[best_model_name]], df_test, env_kwargs, best_model_name, ensemble=False)
            
        plt.figure(figsize=(10,5))
        plt.plot(best_arr, label="Portfolio Value", color="#1f77b4")
        plt.axhline(100000, color='r', linestyle='--', alpha=0.5)
        plt.title(f"Best Model Equity Curve: {best_model_name}")
        plt.ylabel("Portfolio Value ($)")
        plt.xlabel("Time Step (15-min Intervals)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{MODEL_DIR}/best_model_curve.png", dpi=150)
    except Exception as e:
        print("Plotting skipped/failed:", e)
        
    print("Done! Saved model_comparison.json, trade logs, and best_model_stage2.zip")

if __name__ == "__main__":
    main()
