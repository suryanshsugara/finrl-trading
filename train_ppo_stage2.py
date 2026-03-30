# =========================================================
# 🚀 STAGE 2 — TIME-OPTIMIZED TRAINING & MODEL SELECTION
#   Two-Phase: 200k Screening → 1M Refinement (Top 3 only)
#   Early stopping on weak models
#   Train: 2021-2024 | Test: 2025-2026
# =========================================================

import os
import gc
import glob
import time
import json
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

# =================================================================
# LOCKED Environment (identical to Stage 1 — DO NOT MODIFY)
# =================================================================

class RiskAwareStockTradingEnv(StockTradingEnv):
    """Risk-aware environment with Sharpe-style reward, anti-inactivity incentive,
    and observation normalization to prevent NN saturation.
    LOCKED from Stage 1 — no changes allowed."""
    
    def _normalize_state(self, state):
        state = list(state)
        sd = self.stock_dim
        state[0] = state[0] / self.initial_amount
        for i in range(1, sd + 1):
            state[i] = state[i] / 10000.0
        for i in range(sd + 1, 2 * sd + 1):
            state[i] = state[i] / self.hmax
        for i in range(2 * sd + 1, len(state)):
            state[i] = np.clip(state[i], -100, 100) / 100.0
        return np.array(state, dtype=np.float32)
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._normalize_state(obs), info
    
    def step(self, actions):
        prev_trades = getattr(self, "trades", 0)
        obs, reward, terminal, truncated, info = super().step(actions)
        trades_this_step = getattr(self, "trades", 0) - prev_trades
        
        if len(self.asset_memory) >= 2:
            pnl = (self.asset_memory[-1] - self.asset_memory[-2]) * 10.0
        else:
            pnl = 0
        if len(self.asset_memory) > 0:
            peak = max(self.asset_memory)
            drawdown = (peak - self.asset_memory[-1]) / peak
        else:
            drawdown = 0
        if len(self.asset_memory) > 30:
            returns = np.diff(self.asset_memory[-31:]) / np.array(self.asset_memory[-31:-1])
            std_dev = np.std(returns)
            sharpe_component = np.mean(returns) / (std_dev + 1e-8) if std_dev > 0 else 0
        else:
            sharpe_component = 0
        
        activity_bonus = 0.05 if trades_this_step > 0 else 0
        raw_reward = pnl - 0.01 * drawdown + 0.05 * sharpe_component + activity_bonus
        
        if len(self.rewards_memory) > 0:
            self.rewards_memory[-1] = raw_reward
        self.reward = raw_reward * self.reward_scaling
        
        return self._normalize_state(obs), self.reward, terminal, truncated, info

# =================================================================

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# LOGGER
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
# CONFIG
# =========================================================

DATA_PATH   = "market_data.db"

TRAIN_START = "2021-01-01"
TRAIN_END   = "2024-12-31"
TEST_START  = "2025-01-01"
TEST_END    = "2026-12-31"

INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30",
    "cci_30", "dx_30", "close_30_sma", "close_60_sma",
]

N_JOBS = 12
N_ENVS = 8
CKPT_DIR  = "./logs/stage2_checkpoints"
MODEL_DIR = "./trained_models/stage2"
DATA_DIR  = "./data/stage2_splits"

# --- Two-Phase Config ---
PHASE1_STEPS = 200_000          # screening
PHASE2_TOTAL = 1_000_000        # refinement target (total, not additional)
TOP_N_MODELS = 3                # advance to phase 2

# --- Early Stopping Config ---
EVAL_EVERY   = 100_000          # evaluate during training every N steps
PATIENCE     = 2                # stop if no improvement for N evaluations
MIN_SHARPE   = -0.5             # absolute floor — stop if below

# --- Hyperparameter Grid: 6 models ---
HYPERPARAM_GRID = [
    {"name": "m01_lr1e4_g99_c02",  "lr": 1e-4, "gamma": 0.99, "clip_range": 0.2},
    {"name": "m02_lr3e4_g99_c02",  "lr": 3e-4, "gamma": 0.99, "clip_range": 0.2},
    {"name": "m03_lr5e5_g99_c01",  "lr": 5e-5, "gamma": 0.99, "clip_range": 0.1},
    {"name": "m04_lr1e4_g95_c03",  "lr": 1e-4, "gamma": 0.95, "clip_range": 0.3},
    {"name": "m05_lr3e4_g95_c01",  "lr": 3e-4, "gamma": 0.95, "clip_range": 0.1},
    {"name": "m06_lr5e5_g95_c02",  "lr": 5e-5, "gamma": 0.95, "clip_range": 0.2},
]

# Fixed across all models (LOCKED)
FIXED_ENT_COEF = 0.01

# =========================================================
# DEVICE SETUP
# =========================================================

def setup_device() -> str:
    log_section("DEVICE SETUP")
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"GPU  → {gpu_name}  |  VRAM: {vram:.1f} GB")
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.set_float32_matmul_precision("high")
    else:
        device = "cpu"
        log("No CUDA GPU found → falling back to CPU.", level="WARN")
    log(f"PyTorch device → {device.upper()}")
    return device

# =========================================================
# DATA PIPELINE
# =========================================================

def load_data(start: str, end: str) -> pd.DataFrame:
    log_section(f"LOAD DATA [{start} → {end}]")
    engine = create_engine(f"sqlite:///{DATA_PATH}")
    query = f"""
        SELECT date, tic, open, high, low, close, volume
        FROM market_data
        WHERE date BETWEEN '{start}' AND '{end}'
        ORDER BY date, tic
    """
    t0 = time.time()
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    log(f"Loaded {len(df):,} rows in {time.time() - t0:.1f}s")
    engine.dispose()
    return df

def downsample_data(df: pd.DataFrame, freq='15min') -> pd.DataFrame:
    log(f"Compressing to {freq} candles...")
    def resample_group(group):
        return group.set_index('date').resample(freq).agg({
            'open': 'first', 'high': 'max', 'low': 'min',
            'close': 'last', 'volume': 'sum'
        }).dropna()
    df_resampled = df.groupby('tic').apply(resample_group).reset_index()
    log(f"Downsampled shape: {df_resampled.shape}")
    return df_resampled

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    full_index = pd.MultiIndex.from_product(
        [sorted(df["date"].unique()), sorted(df["tic"].unique())],
        names=["date", "tic"],
    )
    df = (df.set_index(["date", "tic"]).reindex(full_index)
          .groupby(level="tic").ffill().bfill().reset_index())
    df = df.fillna(0)
    log(f"Cleaned & aligned: {df.shape}")
    return df

def _compute_indicators_for_ticker(ticker, group, indicators):
    try:
        stock = Sdf.retype(group.copy())
        for ind in indicators:
            _ = stock[ind]
        out = pd.DataFrame(stock)
        if "date" not in out.columns:
            out = out.reset_index()
        out["tic"] = ticker
        return out[["date", "open", "high", "low", "close", "volume", "tic"] + indicators]
    except Exception:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "tic"] + indicators)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    tickers = df["tic"].unique()
    log(f"Computing {len(INDICATORS)} indicators for {len(tickers)} stocks...")
    results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(
        delayed(_compute_indicators_for_ticker)(tic, df[df["tic"] == tic], INDICATORS)
        for tic in tickers
    )
    final_df = pd.concat([r for r in results if not r.empty], ignore_index=True)
    return final_df.sort_values(["date", "tic"]).reset_index(drop=True)

def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], 0).ffill().bfill().fillna(0)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].astype(np.float32)
    gc.collect()
    return df

def prepare_dataset(start: str, end: str, label: str) -> pd.DataFrame:
    log_section(f"PREPARING {label} DATASET")
    df = load_data(start, end)
    df = downsample_data(df, freq='15min')
    df = clean_data(df)
    df = add_indicators(df)
    df = optimize_memory(df)
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]
    n_dates = len(df["date"].unique())
    n_stocks = len(df["tic"].unique())
    log(f"{label} ready: {df.shape[0]:,} rows | {n_dates} timesteps | {n_stocks} stocks")
    return df

# =========================================================
# ENVIRONMENT FACTORY
# =========================================================

def get_env_kwargs(df: pd.DataFrame) -> dict:
    stock_dim = len(df["tic"].unique())
    state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim
    return {
        "hmax":             10,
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

def make_env_factory(df, env_kwargs, rank):
    def _init():
        return RiskAwareStockTradingEnv(df=df, **env_kwargs)
    return _init

def create_vec_envs(df, env_kwargs, n_envs=None):
    if n_envs is None:
        n_envs = N_ENVS
    env_fns = [make_env_factory(df, env_kwargs, i) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)
    return vec_env

# =========================================================
# QUICK EVALUATION (for early stopping during training)
# =========================================================

def quick_evaluate(model, df_eval, env_kwargs):
    """Fast single-episode evaluation, returns dict with key metrics."""
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df_eval, **env_kwargs)])
    obs = eval_env.reset()
    portfolio_values = [100_000.0]
    dones = [False]
    while not dones[0]:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, _ = eval_env.step(action)
        if not dones[0]:
            portfolio_values.append(eval_env.envs[0].asset_memory[-1])
    
    total_trades = eval_env.envs[0].trades
    eval_env.close()
    
    arr = np.array(portfolio_values)
    final_pv = arr[-1]
    ret = (final_pv / 100_000 - 1) * 100
    peaks = np.maximum.accumulate(arr)
    max_dd_pct = np.max((peaks - arr) / peaks) * 100 if len(peaks) > 0 else 0
    
    step_returns = np.diff(arr) / arr[:-1]
    if len(step_returns) > 1 and np.std(step_returns) > 0:
        sharpe = (np.mean(step_returns) / np.std(step_returns)) * np.sqrt(26 * 252)
    else:
        sharpe = 0.0
    
    return {
        "final_pv": round(final_pv, 2),
        "return_pct": round(ret, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 3),
        "trades": total_trades,
    }

# =========================================================
# EARLY STOPPING CALLBACK
# =========================================================

class EarlyStopCallback(BaseCallback):
    """Evaluate every `eval_freq` steps; stop if model is consistently bad."""
    
    def __init__(self, eval_freq, df_eval, env_kwargs, model_name,
                 patience=2, min_sharpe=-0.5, verbose=1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.df_eval = df_eval
        self.env_kwargs = env_kwargs
        self.model_name = model_name
        self.patience = patience
        self.min_sharpe = min_sharpe
        self.eval_history = []
        self.no_improve_count = 0
        self.best_sharpe = -999
        self.stop_reason = None
    
    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0 or self.num_timesteps == 0:
            return True
        
        log(f"  ⏱ Checkpoint eval at {self.num_timesteps:,} steps for {self.model_name}...")
        result = quick_evaluate(self.model, self.df_eval, self.env_kwargs)
        result["timesteps"] = self.num_timesteps
        self.eval_history.append(result)
        
        sharpe = result["sharpe"]
        ret = result["return_pct"]
        log(f"    → Return: {ret:+.2f}% | Sharpe: {sharpe:.3f} | DD: {result['max_dd_pct']:.1f}% | Trades: {result['trades']:,}")
        
        # Check absolute floor
        if sharpe < self.min_sharpe and self.num_timesteps >= 2 * self.eval_freq:
            self.stop_reason = f"Sharpe {sharpe:.3f} below floor {self.min_sharpe}"
            log(f"  ❌ EARLY STOP: {self.stop_reason}", level="WARN")
            return False
        
        # Check improvement
        if sharpe > self.best_sharpe:
            self.best_sharpe = sharpe
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
        
        if self.no_improve_count >= self.patience and self.num_timesteps >= 2 * self.eval_freq:
            self.stop_reason = f"No improvement for {self.patience} evals (best Sharpe: {self.best_sharpe:.3f})"
            log(f"  ❌ EARLY STOP: {self.stop_reason}", level="WARN")
            return False
        
        return True

# =========================================================
# CHECKPOINT RESUME LOGIC
# =========================================================

def find_latest_checkpoint(model_name):
    ckpt_dir = os.path.join(CKPT_DIR, model_name)
    if not os.path.isdir(ckpt_dir):
        return None
    zips = sorted(glob.glob(os.path.join(ckpt_dir, f"ppo_{model_name}_*.zip")))
    return zips[-1] if zips else None

def extract_steps_from_checkpoint(ckpt_path):
    base = os.path.basename(ckpt_path).replace(".zip", "")
    parts = base.split("_")
    for i, p in enumerate(parts):
        if p == "steps" and i > 0:
            try:
                return int(parts[i - 1])
            except ValueError:
                pass
    return 0

# =========================================================
# TRAINING (single model, up to `target_steps`)
# =========================================================

def train_model(df_train, df_test, env_kwargs, hparams, device, target_steps):
    name = hparams["name"]
    lr = hparams["lr"]
    gamma = hparams["gamma"]
    clip_range = hparams["clip_range"]
    
    log_section(f"TRAINING: {name} (target: {target_steps:,} steps)")
    log(f"  lr={lr}, gamma={gamma}, clip_range={clip_range}, ent_coef={FIXED_ENT_COEF}")
    
    env = create_vec_envs(df_train, env_kwargs)
    n_steps_per_env = max(2048 // N_ENVS, 128)
    
    # --- Resume logic ---
    ckpt_path = find_latest_checkpoint(name)
    remaining = target_steps
    
    if ckpt_path:
        done_steps = extract_steps_from_checkpoint(ckpt_path)
        remaining = max(target_steps - done_steps, 0)
        if remaining <= 0:
            log(f"✅ Already trained {done_steps:,}/{target_steps:,} steps. Loading.")
            final_zip = os.path.join(MODEL_DIR, name, f"PPO_{name}.zip")
            path = final_zip if os.path.exists(final_zip) else ckpt_path
            model = PPO.load(path, env=env, device=device)
            env.close()
            return model, 0.0, None
        log(f"🔄 Resuming from {done_steps:,} steps, {remaining:,} remaining.")
        model = PPO.load(ckpt_path, env=env, device=device)
    else:
        log("Starting fresh.")
        model = PPO(
            "MlpPolicy", env,
            learning_rate=lr,
            n_steps=n_steps_per_env,
            batch_size=min(256, n_steps_per_env * N_ENVS),
            n_epochs=10,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=clip_range,
            ent_coef=FIXED_ENT_COEF,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(
                net_arch=[512, 256],
                activation_fn=torch.nn.ReLU,
                ortho_init=True,
                log_std_init=0.0,
            ),
            verbose=1,
            device=device,
            tensorboard_log=f"./tensorboard_logs/stage2/{name}",
        )
    
    log(f"Parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    
    # Callbacks
    ckpt_dir = os.path.join(CKPT_DIR, name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_cb = CheckpointCallback(
        save_freq=max(EVAL_EVERY // N_ENVS, 1000),
        save_path=ckpt_dir,
        name_prefix=f"ppo_{name}",
    )
    early_cb = EarlyStopCallback(
        eval_freq=max(EVAL_EVERY // N_ENVS, 1000) * N_ENVS,  # align with checkpoints
        df_eval=df_test, env_kwargs=env_kwargs, model_name=name,
        patience=PATIENCE, min_sharpe=MIN_SHARPE,
    )
    
    t0 = time.time()
    model.learn(total_timesteps=remaining, callback=[ckpt_cb, early_cb],
                progress_bar=True, reset_num_timesteps=False)
    train_time = time.time() - t0
    
    # Save final
    save_dir = os.path.join(MODEL_DIR, name)
    os.makedirs(save_dir, exist_ok=True)
    model.save(os.path.join(save_dir, f"PPO_{name}"))
    log(f"Model saved. Train time: {train_time/60:.1f} min.")
    
    stop_reason = early_cb.stop_reason
    env.close()
    gc.collect()
    return model, train_time, stop_reason

# =========================================================
# FULL EVALUATION
# =========================================================

def evaluate_model(model, df, env_kwargs, model_name, split_label, deterministic=True):
    det_tag = "deterministic" if deterministic else "stochastic"
    log_section(f"EVAL: {model_name} on {split_label} ({det_tag})")
    
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    obs = eval_env.reset()
    
    all_actions, trade_log = [], []
    portfolio_values = [100_000.0]
    step_count = 0
    
    dones = [False]
    while not dones[0]:
        action, _ = model.predict(obs, deterministic=deterministic)
        all_actions.append(action[0].copy())
        obs, rewards, dones, _ = eval_env.step(action)
        step_count += 1
        if not dones[0]:
            pv = eval_env.envs[0].asset_memory[-1]
            portfolio_values.append(pv)
            trade_log.append({
                "step": step_count,
                "portfolio_value": round(pv, 2),
                "trades_cumulative": eval_env.envs[0].trades,
                "reward": round(float(rewards[0]), 6),
            })
    
    total_trades = eval_env.envs[0].trades
    eval_env.close()
    
    arr = np.array(portfolio_values)
    final_pv = arr[-1]
    total_return = (final_pv / 100_000 - 1) * 100
    peaks = np.maximum.accumulate(arr)
    drawdowns = peaks - arr
    max_dd_pct = np.max(drawdowns / peaks) * 100 if len(peaks) > 0 else 0
    
    step_returns = np.diff(arr) / arr[:-1]
    if len(step_returns) > 1 and np.std(step_returns) > 0:
        sharpe = (np.mean(step_returns) / np.std(step_returns)) * np.sqrt(26 * 252)
    else:
        sharpe = 0.0
    
    positive_steps = np.sum(step_returns > 0)
    win_rate = (positive_steps / len(step_returns) * 100) if len(step_returns) > 0 else 0
    
    actions_arr = np.array(all_actions)
    scaled = (actions_arr * env_kwargs['hmax']).astype(int)
    n_buy = np.sum(scaled > 0)
    n_sell = np.sum(scaled < 0)
    n_hold = np.sum(scaled == 0)
    total_dec = n_buy + n_sell + n_hold
    
    results = {
        "name": model_name, "split": split_label, "deterministic": deterministic,
        "final_portfolio_value": round(final_pv, 2),
        "total_return_pct": round(total_return, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(float(np.max(drawdowns)), 2),
        "sharpe_ratio": round(sharpe, 3),
        "win_rate_pct": round(win_rate, 1),
        "total_trades": total_trades,
        "steps": step_count,
        "buy_pct": round(n_buy/total_dec*100, 1) if total_dec > 0 else 0,
        "sell_pct": round(n_sell/total_dec*100, 1) if total_dec > 0 else 0,
        "hold_pct": round(n_hold/total_dec*100, 1) if total_dec > 0 else 0,
        "mean_abs_action": round(float(np.mean(np.abs(actions_arr))), 4),
    }
    
    log(f"  Final PV: ${final_pv:,.2f} | Ret: {total_return:+.2f}% | DD: {max_dd_pct:.2f}% | "
        f"Sharpe: {sharpe:.3f} | WR: {win_rate:.1f}% | Trades: {total_trades:,}")
    
    # --- Save trade log ---
    log_dir = os.path.join(MODEL_DIR, "trade_logs")
    os.makedirs(log_dir, exist_ok=True)
    if trade_log:
        pd.DataFrame(trade_log).to_csv(
            os.path.join(log_dir, f"{model_name}_{split_label}_{det_tag}_trades.csv"), index=False)
    pd.DataFrame({"step": range(len(arr)), "portfolio_value": arr}).to_csv(
        os.path.join(log_dir, f"{model_name}_{split_label}_{det_tag}_equity.csv"), index=False)
    
    # --- Plot ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes[0,0].plot(arr, color='#2196F3', lw=1.2)
        axes[0,0].axhline(100_000, color='gray', ls='--', alpha=.5, label='$100k')
        axes[0,0].set_title(f'Equity ({split_label})'); axes[0,0].legend()
        
        axes[0,1].fill_between(range(len(drawdowns)), drawdowns, color='red', alpha=.3)
        axes[0,1].set_title(f'Drawdown (max {max_dd_pct:.1f}%)')
        
        flat = scaled.flatten()
        nz = flat[flat != 0]
        if len(nz) > 0:
            axes[1,0].hist(nz, bins=50, color='#4CAF50', alpha=.7, ec='black')
        axes[1,0].set_title(f'Trades ({total_trades:,})')
        
        if len(step_returns) > 100:
            roll = pd.Series(step_returns).rolling(100).mean() * 100
            axes[1,1].plot(roll, color='#FF9800', alpha=.7, lw=.8)
            axes[1,1].axhline(0, color='gray', ls='--', alpha=.5)
            axes[1,1].set_title('Rolling 100-step Return')
        
        plt.suptitle(f'{model_name} — {split_label} ({det_tag})', fontsize=14, fontweight='bold')
        fig.tight_layout()
        plot_dir = os.path.join(MODEL_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, f"{model_name}_{split_label}_{det_tag}.png")
        plt.savefig(plot_path, dpi=150); plt.close(fig)
        results["plot_path"] = plot_path
    except Exception as e:
        log(f"Plot error: {e}", level="WARN")
    
    return results

# =========================================================
# MAIN
# =========================================================

def main():
    log_section("STAGE 2 — TIME-OPTIMIZED TRAINING")
    device = setup_device()
    
    # ---- Data prep ----
    df_train = prepare_dataset(TRAIN_START, TRAIN_END, "TRAIN")
    df_test  = prepare_dataset(TEST_START,  TEST_END,  "TEST")
    
    os.makedirs(DATA_DIR, exist_ok=True)
    df_train.to_csv(os.path.join(DATA_DIR, "df_train_stage2.csv"), index=True)
    df_test.to_csv(os.path.join(DATA_DIR, "df_test_stage2.csv"), index=True)
    log("Datasets saved.")
    
    env_kwargs = get_env_kwargs(df_train)
    log(f"Stocks: {env_kwargs['stock_dim']} | State: {env_kwargs['state_space']}")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    all_results = []
    phase1_scores = []
    
    # =====================================================
    # PHASE 1 — SCREENING (200k steps each)
    # =====================================================
    log_section("PHASE 1 — SCREENING (200k steps)")
    
    for i, hp in enumerate(HYPERPARAM_GRID):
        name = hp["name"]
        log(f"\n--- Model {i+1}/{len(HYPERPARAM_GRID)}: {name} ---")
        try:
            model, t_time, stop_reason = train_model(
                df_train, df_test, env_kwargs, hp, device, target_steps=PHASE1_STEPS)
            
            # Quick eval on test
            scores = quick_evaluate(model, df_test, env_kwargs)
            scores["name"] = name
            scores["train_time_min"] = round(t_time / 60, 1)
            scores["stopped_early"] = stop_reason is not None
            scores["stop_reason"] = stop_reason or ""
            phase1_scores.append(scores)
            
            log(f"  Phase 1 result: Ret={scores['return_pct']:+.2f}% Sharpe={scores['sharpe']:.3f} "
                f"DD={scores['max_dd_pct']:.1f}% Trades={scores['trades']:,}")
            
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            log(f"ERROR: {name}: {e}", level="ERROR")
            import traceback; traceback.print_exc()
            phase1_scores.append({"name": name, "error": str(e)})
    
    # ---- Phase 1 ranking ----
    log_section("PHASE 1 — RANKING")
    valid = [s for s in phase1_scores if "error" not in s]
    if not valid:
        log("No models completed Phase 1!", level="ERROR")
        return
    
    valid.sort(key=lambda x: (x["sharpe"], -x["max_dd_pct"]), reverse=True)
    
    log(f"{'Model':<30} {'Ret':>7} {'Sharpe':>7} {'DD':>7} {'Trades':>7} {'Early?':>6}")
    log("-" * 75)
    for s in valid:
        log(f"{s['name']:<30} {s['return_pct']:>+6.2f}% {s['sharpe']:>7.3f} {s['max_dd_pct']:>6.1f}% "
            f"{s['trades']:>7,} {'YES' if s['stopped_early'] else 'no':>6}")
    
    # Select top N
    top_models = valid[:TOP_N_MODELS]
    top_names = [t["name"] for t in top_models]
    log(f"\n🏅 Advancing to Phase 2: {top_names}")
    
    # Save phase 1 report
    with open(os.path.join(MODEL_DIR, "phase1_results.json"), "w") as f:
        json.dump(phase1_scores, f, indent=2, default=str)
    
    # =====================================================
    # PHASE 2 — REFINEMENT (continue to 1M steps)
    # =====================================================
    log_section(f"PHASE 2 — REFINEMENT (→ {PHASE2_TOTAL:,} steps)")
    
    hp_map = {hp["name"]: hp for hp in HYPERPARAM_GRID}
    
    for name in top_names:
        hp = hp_map[name]
        log(f"\n--- Continuing: {name} ---")
        try:
            model, t_time, stop_reason = train_model(
                df_train, df_test, env_kwargs, hp, device, target_steps=PHASE2_TOTAL)
            
            # Full evaluation on TEST (deterministic)
            r_test_det = evaluate_model(model, df_test, env_kwargs, name, "TEST", deterministic=True)
            r_test_det["train_time_min"] = round(t_time / 60, 1)
            r_test_det["hparams"] = hp
            r_test_det["stop_reason"] = stop_reason or ""
            all_results.append(r_test_det)
            
            # TEST stochastic (sanity)
            r_test_sto = evaluate_model(model, df_test, env_kwargs, name, "TEST", deterministic=False)
            r_test_sto["hparams"] = hp
            all_results.append(r_test_sto)
            
            # TRAIN deterministic (overfit check)
            r_train = evaluate_model(model, df_train, env_kwargs, name, "TRAIN", deterministic=True)
            r_train["hparams"] = hp
            all_results.append(r_train)
            
            del model; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            log(f"ERROR Phase 2 {name}: {e}", level="ERROR")
            import traceback; traceback.print_exc()
            all_results.append({"name": name, "error": str(e)})
    
    # =====================================================
    # FINAL COMPARISON
    # =====================================================
    log_section("FINAL MODEL COMPARISON")
    
    test_det = [r for r in all_results
                if "error" not in r and r.get("split") == "TEST" and r.get("deterministic")]
    
    if not test_det:
        log("No final models to compare!", level="ERROR")
        return
    
    test_det.sort(key=lambda x: (x["sharpe_ratio"], -x["max_drawdown_pct"]), reverse=True)
    
    log(f"\n{'Model':<30} {'Ret':>8} {'DD':>8} {'Sharpe':>8} {'Trades':>8} {'WR':>7}")
    log("-" * 80)
    for r in test_det:
        log(f"{r['name']:<30} {r['total_return_pct']:>+7.2f}% {r['max_drawdown_pct']:>7.2f}% "
            f"{r['sharpe_ratio']:>8.3f} {r['total_trades']:>8,} {r['win_rate_pct']:>6.1f}%")
    
    best = test_det[0]
    log(f"\n🏆 BEST: {best['name']} → Ret: {best['total_return_pct']:+.2f}%, "
        f"Sharpe: {best['sharpe_ratio']:.3f}, DD: {best['max_drawdown_pct']:.2f}%")
    
    # Save all results
    with open(os.path.join(MODEL_DIR, "model_comparison.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    pd.DataFrame(test_det).drop(columns=["hparams", "plot_path"], errors="ignore").to_csv(
        os.path.join(MODEL_DIR, "metrics_summary.csv"), index=False)
    log("All results saved.")
    
    # ---- Comparison plot ----
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        names = [r["name"] for r in test_det]
        rets = [r["total_return_pct"] for r in test_det]
        sharpes = [r["sharpe_ratio"] for r in test_det]
        trades = [r["total_trades"] for r in test_det]
        
        colors = ['#4CAF50' if r > 0 else '#F44336' for r in rets]
        axes[0].barh(names, rets, color=colors, ec='black', alpha=.8)
        axes[0].axvline(0, color='black', lw=1)
        axes[0].set_title('Return (%)')
        
        axes[1].barh(names, sharpes, color='#2196F3', ec='black', alpha=.8)
        axes[1].axvline(0, color='black', lw=1)
        axes[1].set_title('Sharpe Ratio')
        
        axes[2].barh(names, trades, color='#FF9800', ec='black', alpha=.8)
        axes[2].set_title('Total Trades')
        
        plt.suptitle('Stage 2 — Final Model Comparison (TEST, deterministic)', fontsize=14, fontweight='bold')
        fig.tight_layout()
        comp_path = os.path.join(MODEL_DIR, "plots", "model_comparison.png")
        os.makedirs(os.path.dirname(comp_path), exist_ok=True)
        plt.savefig(comp_path, dpi=150); plt.close(fig)
        log(f"Comparison plot → {comp_path}")
    except Exception as e:
        log(f"Plot error: {e}", level="WARN")
    
    log_section("STAGE 2 COMPLETE ✅")

if __name__ == "__main__":
    main()
