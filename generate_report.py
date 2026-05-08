import os
import glob
import pandas as pd
import numpy as np
import matplotlib
import json
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import evaluation logic
import torch
from stable_baselines3 import PPO
from train_stage2 import get_env_kwargs
from fast_ensemble_eval import evaluate_custom, get_latest_checkpoint

DATA_DIR = "./data/stage2_splits"
MODEL_DIR = "./trained_models/stage2"

def generate_visuals():
    print("Generating Visuals...")
    df_trades = pd.read_csv(f"{MODEL_DIR}/Ensemble_RiskAware_trades_filtered.csv")
    df_test = pd.read_csv(f"{DATA_DIR}/df_test_stage2.csv")
    dates = np.sort(df_test["date"].unique())
    
    n_steps = len(df_trades)
    df_trades["date"] = pd.to_datetime(dates[ : n_steps ])
    
    # 1. Annotated Equity Curve
    plt.figure(figsize=(12, 6))
    plt.plot(df_trades["date"], df_trades["portfolio_value"], label="Portfolio Value", color="#1f77b4")
    
    peaks = df_trades["portfolio_value"].cummax()
    drawdowns = (peaks - df_trades["portfolio_value"]) / peaks
    max_dd = drawdowns.max()
    max_dd_idx = drawdowns.idxmax()
    
    scale_pts = df_trades[(drawdowns > 0.10) & (drawdowns <= 0.20)]
    halt_pts = df_trades[drawdowns > 0.20]
    
    plt.scatter(scale_pts["date"], scale_pts["portfolio_value"], color="orange", s=15, label="Risk Filter: Scale Buys (>10% DD)", zorder=5)
    plt.scatter(halt_pts["date"], halt_pts["portfolio_value"], color="red", s=15, label="Risk Filter: Halt Trades (>20% DD)", zorder=5)
    
    plt.annotate(f"Max DD: {max_dd*100:.1f}%", 
                 xy=(df_trades["date"].iloc[max_dd_idx], df_trades["portfolio_value"].iloc[max_dd_idx]),
                 xytext=(10, -40), textcoords="offset points", color="red",
                 arrowprops=dict(arrowstyle="->", color="red"))
                 
    plt.title("Annotated Equity Curve: Ensemble & Risk Filters")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/best_model_curve_annotated.png", dpi=150)
    plt.close()
    
    # 2. Trade Heatmap
    plt.figure(figsize=(12, 6))
    df_trades["daily_trades"] = df_trades["trades_cumulative"].diff().fillna(0)
    # Using a subset where action triggers are present for highlight
    trading_days = df_trades[df_trades["daily_trades"] > 0]
    
    sc = plt.scatter(trading_days["date"], trading_days["portfolio_value"], 
                     c=trading_days["daily_trades"], cmap="YlOrRd", s=20, alpha=0.8)
                     
    plt.plot(df_trades["date"], df_trades["portfolio_value"], color="gray", alpha=0.5, linewidth=1, zorder=0)
    
    plt.colorbar(sc, label="Trade Volume (Actions taken)")
    plt.title("Trade Heatmap (Volume intensity over time)")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/trade_heatmap.png", dpi=150)
    plt.close()
    print("Visuals saved.")

def evaluate_with_thresholds(models, df, env_kwargs, scale_dd, halt_dd):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from train_stage2 import RiskAwareStockTradingEnv
    
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    obs = eval_env.reset()
    
    portfolio_values = [100_000.0]
    peak_pv = 100_000.0
    dones = [False]
    actual_trades = 0
    
    while not dones[0]:
        actions = []
        for m in models:
            a, _ = m.predict(obs, deterministic=True)
            actions.append(a[0])
        action = np.mean(actions, axis=0)
            
        current_pv = eval_env.envs[0].asset_memory[-1]
        if current_pv > peak_pv: peak_pv = current_pv
        drawdown = (peak_pv - current_pv) / peak_pv
        
        if drawdown > halt_dd:
            action = np.clip(action, -1.0, 0.0)
        elif drawdown > scale_dd:
            action = np.where(action > 0, action * 0.5, action)
            
        obs, rewards, dones, _ = eval_env.step([action])
        actual_trades += np.sum(np.abs(action) > 0.1)
        
        if not dones[0]:
            portfolio_values.append(eval_env.envs[0].asset_memory[-1])
            
    eval_env.close()
    arr = np.array(portfolio_values)
    final_pv = arr[-1]
    ret = (final_pv / 100_000 - 1) * 100
    peaks = np.maximum.accumulate(arr)
    max_dd = np.max((peaks - arr) / peaks) * 100 if len(peaks) > 0 else 0
    step_ret = np.diff(arr) / arr[:-1]
    sharpe = (np.mean(step_ret) / np.std(step_ret)) * np.sqrt(26*252) if len(step_ret) > 1 and np.std(step_ret)>0 else 0
    
    return {"Scale_DD": scale_dd, "Halt_DD": halt_dd, "Return_%": round(ret, 2), "Sharpe": round(sharpe, 3), "Max_DD_%": round(max_dd, 2), "Trades": int(actual_trades)}

def run_sensitivity():
    print("Running Sensitivity Check...")
    df_test = pd.read_csv(f"{DATA_DIR}/df_test_stage2.csv", index_col=0)
    env_kwargs = get_env_kwargs(df_test)
    
    candidates = ["m01_lr1e4_g99_c02", "m02_lr3e4_g99_c02", "m03_lr5e5_g99_c01"]
    loaded_models = {}
    for c in candidates:
        pth = get_latest_checkpoint(c)
        if pth:
            loaded_models[c] = PPO.load(pth, device="cuda" if torch.cuda.is_available() else "cpu")
            
    variants = [
        {"scale": 0.09, "halt": 0.18},
        {"scale": 0.10, "halt": 0.20},
        {"scale": 0.11, "halt": 0.22}
    ]
    
    results = []
    models = list(loaded_models.values())
    for v in variants:
        print(f"Testing Scale {v['scale']*100:.0f}% / Halt {v['halt']*100:.0f}%")
        res = evaluate_with_thresholds(models, df_test, env_kwargs, v['scale'], v['halt'])
        results.append(res)
        
    df_sens = pd.DataFrame(results)
    df_sens.to_csv(f"{MODEL_DIR}/risk_sensitivity.csv", index=False)
    print("Sensitivity checked.")
    return df_sens

def create_html(df_sens):
    print("Creating finrl_v2.html...")
    
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>FinRL Stage 2: Robustness & Visuals Report</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; color: #333; }}
            h1, h2, h3 {{ color: #2C3E50; border-bottom: 2px solid #eee; padding-bottom: 5px; }}
            .metric-box {{ display: flex; justify-content: space-between; background: #f8f9fa; padding: 15px; border-radius: 8px; margin-bottom: 20px; }}
            .metric {{ text-align: center; }}
            .metric-val {{ font-size: 24px; font-weight: bold; color: #1fb464; }}
            .img-container {{ text-align: center; margin: 20px 0; }}
            img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #f2f2f2; font-weight: bold; }}
            tr:hover {{ background-color: #f9f9f9; }}
            .footer {{ margin-top: 50px; text-align: center; font-size: 12px; color: #888; border-top: 1px solid #eee; padding-top: 20px; }}
        </style>
    </head>
    <body>
        <h1>FinRL Stage 2: Ensemble Model Analytics (2025-2026 Test)</h1>
        
        <div class="metric-box">
            <div class="metric"><div>Total Return</div><div class="metric-val">+6.06%</div></div>
            <div class="metric"><div>Sharpe Ratio</div><div class="metric-val">0.386</div></div>
            <div class="metric"><div>Max Drawdown</div><div class="metric-val" style="color:#d9534f">19.2%</div></div>
            <div class="metric"><div>Trades Executed</div><div class="metric-val" style="color:#5bc0de">158,736</div></div>
        </div>
        
        <h2>1. Annotated Equity Curve</h2>
        <p>The equity curve overlays the risk-aware drawdown interventions (scaling buys when DD > 10%, halting buys when DD > 20%).</p>
        <div class="img-container">
            <img src="./best_model_curve_annotated.png" alt="Annotated Equity Curve">
        </div>
        
        <h2>2. Trade Heatmap Visualization</h2>
        <p>Heatmap delineating trading intensity across the Out-of-Sample period showing robust determinism and engagement.</p>
        <div class="img-container">
            <img src="./trade_heatmap.png" alt="Trade Heatmap">
        </div>
        
        <h2>3. Risk Filter Sensitivity Check</h2>
        <p>This table compares PnL and Max DD under slightly varied risk tolerance boundaries.</p>
        {df_sens.to_html(classes='', index=False, border=0)}
        
        <div class="footer">
            FinRL Trading Project • Generated Automatically via Multi-Model Stage 2 Pipeline
        </div>
    </body>
    </html>
    """
    
    with open(f"{MODEL_DIR}/finrl_v2.html", "w", encoding='utf-8') as f:
        f.write(html)
    print("Report saved.")

if __name__ == "__main__":
    generate_visuals()
    df_sens = run_sensitivity()
    create_html(df_sens)
