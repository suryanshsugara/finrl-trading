# =========================================================
# 🚀 FINRL NATIVE + PPO — MULTIPROCESSED PIPELINE
#   Target: i7-12700H (14c) | 16GB RAM | RTX 3060 6GB
# =========================================================

import os
import gc
import time
import warnings
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine
from joblib import Parallel, delayed

from stockstats import StockDataFrame as Sdf

# --- Using Official FinRL Environment ---
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

class RiskAwareStockTradingEnv(StockTradingEnv):
    """Risk-aware environment with Sharpe-style reward, anti-inactivity incentive,
    and observation normalization to prevent NN saturation."""
    
    def _normalize_state(self, state):
        """Normalize state vector so NN receives values in reasonable range."""
        state = list(state)  # make mutable copy
        sd = self.stock_dim
        
        # state[0] = cash → divide by initial amount
        state[0] = state[0] / self.initial_amount
        
        # state[1:sd+1] = stock prices → divide by 10000 (brings ~100-12000 to 0.01-1.2)
        for i in range(1, sd + 1):
            state[i] = state[i] / 10000.0
        
        # state[sd+1:2*sd+1] = shares held → divide by hmax
        for i in range(sd + 1, 2 * sd + 1):
            state[i] = state[i] / self.hmax
        
        # state[2*sd+1:] = technical indicators → clip to [-10, 10] and scale by /10
        for i in range(2 * sd + 1, len(state)):
            state[i] = np.clip(state[i], -100, 100) / 100.0
        
        return np.array(state, dtype=np.float32)
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._normalize_state(obs), info
    
    def step(self, actions):
        prev_trades = getattr(self, "trades", 0)
        
        # --- ACTION SMOOTHING PENALTY (minimal) ---
        if not hasattr(self, 'prev_actions'):
            self.prev_actions = np.zeros_like(actions)
        action_diff = np.mean(np.abs(actions - self.prev_actions))
        self.prev_actions = actions.copy()
        action_penalty = 0.0  # Disabled — let the agent trade freely
        # Position cap removed — let agent take full conviction bets

        obs, reward, terminal, truncated, info = super().step(actions)
        
        trades_this_step = getattr(self, "trades", 0) - prev_trades
        
        # --- PHASE 1 REWARD FUNCTION ---
        if len(self.asset_memory) >= 2:
            step_return = (self.asset_memory[-1] - self.asset_memory[-2]) / self.asset_memory[-2]
            returns_pct = step_return * 100.0
        else:
            returns_pct = 0.0
            
        # Drawdown penalty
        if len(self.asset_memory) > 0:
            peak = max(self.asset_memory)
            drawdown = ((peak - self.asset_memory[-1]) / peak) * 100.0
        else:
            drawdown = 0.0
            
        # Volatility penalty (std of last 10 step returns)
        if len(self.asset_memory) > 10:
            past_returns = np.diff(self.asset_memory[-11:]) / np.array(self.asset_memory[-11:-1])
            volatility = np.std(past_returns) * 100.0
        else:
            volatility = 0.0
        
        # reward = returns - λ₁ * volatility - λ₂ * drawdown
        lambda_1 = 0.01
        lambda_2 = 0.01
        trade_penalty = 0.0
        
        # Pure return-maximizing reward with 1000x amplification
        raw_reward = (returns_pct * 1000.0) - (lambda_1 * volatility) - (lambda_2 * drawdown)
        
        # Wide clip
        self.reward = float(np.clip(raw_reward, -100.0, 100.0))
        
        if len(self.rewards_memory) > 0:
            self.rewards_memory[-1] = self.reward
            
        return self._normalize_state(obs), self.reward, terminal, truncated, info

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 🕒 LOGGER
# =========================================================

_pipeline_start = time.time()

def log(msg: str, level: str = "INFO"):
    elapsed = time.time() - _pipeline_start
    ts = datetime.now().strftime("%H:%M:%S")
    mins, secs = divmod(int(elapsed), 60)
    print(f"[{ts}] [{level}] (+{mins:02d}m{secs:02d}s) {msg}")

def log_section(title: str):
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}")

# =========================================================
# 1️⃣ CONFIG
# =========================================================

DATA_PATH   = "market_data.db"
TRAIN_START = "2024-01-01"
TRAIN_END   = "2025-01-01"

INDICATORS = [
    "close_5_sma", "close_20_sma", "rsi_14"
]

TOTAL_TIMESTEPS = 2_000_000
N_JOBS = 12           
N_ENVS = 8            
CKPT_DIR  = "./logs/checkpoints_maxret"
MODEL_DIR = "./trained_models_maxret"

# Max-return config
HYPERPARAM_GRID = [
    {"name": "max_return", "lr": 3e-4, "gamma": 0.99, "ent_coef": 0.005},
]
SEEDS = [42]

# =========================================================
# 2️⃣ DEVICE SETUP
# =========================================================

def setup_device() -> str:
    log_section("DEVICE SETUP")
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"GPU  → {gpu_name}  |  VRAM: {vram:.1f} GB")

        torch.backends.cudnn.benchmark   = True
        torch.backends.cudnn.deterministic = False
        torch.set_float32_matmul_precision("high")
    else:
        device = "cpu"
        log("No CUDA GPU found → falling back to CPU.", level="WARN")

    log(f"PyTorch device → {device.upper()}")
    return device

# =========================================================
# 3️⃣ DATA PIPELINE (Load, Clean, Features, Optimize)
# =========================================================

def load_data() -> pd.DataFrame:
    log_section("STEP 1 — LOAD DATA")
    engine = create_engine(f"sqlite:///{DATA_PATH}")
    query = f"""
        SELECT date, tic, open, high, low, close, volume
        FROM market_data
        WHERE date BETWEEN '{TRAIN_START}' AND '{TRAIN_END}'
        ORDER BY date, tic
    """
    t0 = time.time()
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    log(f"Loaded {len(df):,} rows in {time.time() - t0:.1f}s")
    engine.dispose()
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    log_section("STEP 2 — CLEAN & ALIGN")
    full_index = pd.MultiIndex.from_product(
        [sorted(df["date"].unique()), sorted(df["tic"].unique())],
        names=["date", "tic"],
    )
    df = (df.set_index(["date", "tic"]).reindex(full_index)
          .groupby(level="tic").ffill().bfill().reset_index())
    df = df.fillna(0)
    log(f"Aligned shape: {df.shape}")
    return df

def downsample_data(df: pd.DataFrame, freq='15min') -> pd.DataFrame:
    log_section("STEP 2.5 — DOWNSAMPLE DATA")
    log(f"Compressing 1-minute data into {freq} candles...")
    def resample_group(group):
        return group.set_index('date').resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
    df_resampled = df.groupby('tic').apply(resample_group).reset_index()
    log(f"Downsampled shape: {df_resampled.shape}")
    return df_resampled

def _compute_indicators_for_ticker(ticker: str, group: pd.DataFrame, indicators: list) -> pd.DataFrame:
    try:
        stock = Sdf.retype(group.copy())
        for ind in indicators: _ = stock[ind]
        out = pd.DataFrame(stock)
        if "date" not in out.columns: out = out.reset_index()
        out["tic"] = ticker
        return out[["date", "open", "high", "low", "close", "volume", "tic"] + indicators]
    except Exception:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "tic"] + indicators)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    log_section("STEP 3 — FEATURE ENGINEERING")
    tickers = df["tic"].unique()
    log(f"Computing {len(INDICATORS)} indicators using {N_JOBS} workers...")
    results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(
        delayed(_compute_indicators_for_ticker)(tic, df[df["tic"] == tic], INDICATORS)
        for tic in tickers
    )
    final_df = pd.concat([r for r in results if not r.empty], ignore_index=True)
    return final_df.sort_values(["date", "tic"]).reset_index(drop=True)

def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    log_section("STEP 4 — MEMORY OPTIMIZATION")
    before_mb = df.memory_usage(deep=True).sum() / 1e6
    df = df.replace([np.inf, -np.inf], 0).ffill().bfill().fillna(0)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].astype(np.float32)
    after_mb = df.memory_usage(deep=True).sum() / 1e6
    log(f"RAM: {before_mb:.0f} MB → {after_mb:.0f} MB  (saved {before_mb - after_mb:.0f} MB)")
    gc.collect()
    return df

# =========================================================
# 4️⃣ FinRL ENVIRONMENT MULTIPROCESSING
# =========================================================

def make_env_factory(df: pd.DataFrame, env_kwargs: dict, rank: int):
    """Factory function required for SubprocVecEnv"""
    def _init():
        # Instantiate the official FinRL environment
        env = RiskAwareStockTradingEnv(df=df, **env_kwargs)
        return env
    return _init

def create_vec_envs(df: pd.DataFrame) -> VecMonitor:
    log_section("STEP 5 — ENVIRONMENT SETUP")
    
    stock_dim = len(df["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim
    
    log(f"Stocks: {stock_dim}  |  State-space dim: {state_space}")
    
    env_kwargs = {
        "hmax":             100,
        "initial_amount":   100_000,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct":     [0.001] * stock_dim,
        "sell_cost_pct":    [0.001] * stock_dim,
        "state_space":      state_space,
        "stock_dim":        stock_dim,
        "tech_indicator_list": INDICATORS,
        "action_space":     stock_dim,
        "reward_scaling":   1e-4,
    }

    log(f"Spawning {N_ENVS} parallel FinRL environments via SubprocVecEnv...")
    
    # Create N_ENVS isolated processes, each running a FinRL StockTradingEnv
    env_fns = [make_env_factory(df, env_kwargs, i) for i in range(N_ENVS)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)
    # NOTE: VecNormalize removed — it dampened exploration signals and kept agent inactive
    
    return vec_env, env_kwargs

# =========================================================
# 5️⃣ PPO MODEL
# =========================================================

def linear_schedule(initial_lr: float, final_lr: float):
    def schedule(progress_remaining: float) -> float:
        return final_lr + progress_remaining * (initial_lr - final_lr)
    return schedule

def train_model(env: VecMonitor, device: str, config: dict, seed: int) -> PPO:
    log_section(f"STEP 6 — PPO TRAINING [{config['name']} | Seed: {seed}]")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    n_steps_per_env = 1024

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate = config["lr"],
        n_steps       = n_steps_per_env, 
        batch_size    = 2048,            
        n_epochs      = 10,              
        gamma         = config["gamma"],            
        gae_lambda    = 0.95,            
        clip_range    = 0.2,             
        ent_coef      = config["ent_coef"],           
        vf_coef       = 0.5,             
        max_grad_norm = 0.5,             
        policy_kwargs = dict(
            net_arch=[512, 256],
            activation_fn=torch.nn.ReLU,
            ortho_init=True,
            log_std_init=0.0,
        ),
        verbose       = 0,
        device        = device,
        seed          = seed,
    )

    log(f"Training for {TOTAL_TIMESTEPS:,} timesteps | Envs: {N_ENVS}")

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)
    
    log(f"Training finished in {(time.time() - t0) / 60:.1f} min.")
    return model

# =========================================================
# 6️⃣ EVALUATION (BACKTESTING)
# =========================================================

def evaluate_model(model: PPO, df: pd.DataFrame, env_kwargs: dict, run_name: str, save_plot: bool = False):
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    obs = eval_env.reset()
    all_actions = []
    step_count = 0
    dones = [False]
    portfolio_values = [100_000.0]
    cumulative_trades = 0
    
    while not dones[0]:
        action, _states = model.predict(obs, deterministic=True)
        all_actions.append(action[0].copy())
        obs, rewards, dones, info = eval_env.step(action)
        step_count += 1
        
        if not dones[0]:
            env_inst = eval_env.envs[0]
            portfolio_values.append(env_inst.asset_memory[-1])
            cumulative_trades = env_inst.trades
            
    total_trades = cumulative_trades
    account_values = portfolio_values
    final_portfolio_value = account_values[-1]
    
    account_arr = np.array(account_values)
    peaks = np.maximum.accumulate(account_arr)
    drawdowns = peaks - account_arr
    max_drawdown = np.max(drawdowns)
    max_drawdown_pct = np.max(drawdowns / peaks) * 100 if len(peaks) > 0 else 0
    
    step_returns = np.diff(account_arr) / account_arr[:-1]
    if len(step_returns) > 1 and np.std(step_returns) > 0:
        sharpe = (np.mean(step_returns) / np.std(step_returns)) * np.sqrt(26 * 252)
    else:
        sharpe = 0.0

    ret_pct = ((final_portfolio_value / 100_000) - 1) * 100
    
    log(f"  → Ret: {ret_pct:+.2f}% | Sharpe: {sharpe:.2f} | Max DD: {max_drawdown_pct:.2f}% | Trades: {total_trades}")
    
    if save_plot:
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            axes[0, 0].plot(account_values, color='#2196F3', linewidth=1.5)
            axes[0, 0].axhline(y=100_000, color='gray', linestyle='--', alpha=0.5, label='Initial')
            axes[0, 0].set_title('Equity Curve')
            axes[0, 0].legend()
            
            axes[0, 1].fill_between(range(len(drawdowns)), drawdowns, color='red', alpha=0.3)
            axes[0, 1].set_title(f'Drawdown (Max: {max_drawdown_pct:.1f}%)')
            
            actions_arr = np.array(all_actions)
            scaled_actions = (actions_arr * env_kwargs['hmax']).astype(int)
            flat_scaled = scaled_actions.flatten()
            non_zero = flat_scaled[flat_scaled != 0]
            if len(non_zero) > 0:
                axes[1, 0].hist(non_zero, bins=50, color='#4CAF50', alpha=0.7)
            axes[1, 0].set_title(f'Trade Distribution ({total_trades:,} trades)')
            
            mean_abs_per_step = np.mean(np.abs(actions_arr), axis=1)
            axes[1, 1].plot(mean_abs_per_step, color='#FF9800', alpha=0.7)
            axes[1, 1].set_title('Mean |Action| (Overtrading Penalty Effect)')
            
            plt.suptitle(f'Phase 2 Agent — {run_name}', fontsize=14, fontweight='bold')
            fig.tight_layout()
            
            plot_path = "phase2_evaluation.png"
            plt.savefig(plot_path, dpi=150)
            log(f"Saved evaluation plot to {plot_path}")
            plt.close(fig)
        except Exception as e:
            log(f"Could not generate plot: {e}", level="WARN")

    return {
        "run": run_name,
        "return_pct": ret_pct,
        "sharpe": sharpe,
        "max_dd_pct": max_drawdown_pct,
        "trades": total_trades,
        "model": model,
    }

# =========================================================
# 7️⃣ MAIN
# =========================================================

def main():
    log_section("FINRL MULTIPROCESS PIPELINE — PHASE 2 START")
    device = setup_device()

    df = load_data()
    df = downsample_data(df, freq='15min')
    df = clean_data(df)
    df = add_indicators(df)
    df = optimize_memory(df)

    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]

    env, env_kwargs = create_vec_envs(df)
    
    all_results = []
    
    log_section("STARTING 6-RUN EXPERIMENT SWEEP")
    for config in HYPERPARAM_GRID:
        for seed in SEEDS:
            run_name = f"{config['name']}_s{seed}"
            model = train_model(env, device, config, seed)
            
            # Evaluate this model immediately
            metrics = evaluate_model(model, df, env_kwargs, run_name, save_plot=False)
            all_results.append(metrics)
            
            # Cleanup to avoid VRAM exhaustion
            if device == "cuda":
                torch.cuda.empty_cache()
            
    log_section("EXPERIMENT RESULTS")
    all_results.sort(key=lambda x: x["return_pct"], reverse=True)
    
    log(f"{'Run Name':<20} | {'Return':>8} | {'Sharpe':>7} | {'Max DD':>7} | {'Trades':>7}")
    log("-" * 65)
    for r in all_results:
        log(f"{r['run']:<20} | {r['return_pct']:>7.2f}% | {r['sharpe']:>7.2f} | {r['max_dd_pct']:>6.2f}% | {r['trades']:>7}")
        
    # Get best configuration by median return
    config_a_runs = [r for r in all_results if "config_A" in r['run']]
    config_b_runs = [r for r in all_results if "config_B" in r['run']]
    
    med_a = np.median([r['return_pct'] for r in config_a_runs])
    med_b = np.median([r['return_pct'] for r in config_b_runs])
    
    log(f"Median Return Config A: {med_a:+.2f}%")
    log(f"Median Return Config B: {med_b:+.2f}%")
    
    best_config_runs = config_a_runs if med_a > med_b else config_b_runs
    best_config_runs.sort(key=lambda x: x["return_pct"])
    
    # Select median of the 3 runs natively
    median_run = best_config_runs[len(best_config_runs)//2]
    
    log_section(f"🏆 SELECTED FINAL RUN: {median_run['run']}")
    log(f"Final Return:  {median_run['return_pct']:+.2f}%")
    log(f"Final Sharpe:  {median_run['sharpe']:.2f}")
    log(f"Final Max DD:  {median_run['max_dd_pct']:.2f}%")
    log(f"Final Trades:  {median_run['trades']}")
    
    log("Re-evaluating the selected median model to save the final equity plot...")
    evaluate_model(median_run['model'], df, env_kwargs, median_run['run'], save_plot=True)
    
    save_path = os.path.join(MODEL_DIR, f"PPO_phase2_{median_run['run']}")
    median_run['model'].save(save_path)
    log(f"Final model deployed to: {save_path}.zip")

    log_section("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()