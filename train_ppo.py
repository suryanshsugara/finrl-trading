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
        
        # --- PHASE 1 CONSTRAINTS ---
        # Limit position size <= 25% capital.
        total_asset = self.state[0] + sum(
            np.array(self.state[1:(self.stock_dim + 1)]) * 
            np.array(self.state[(self.stock_dim + 1):(self.stock_dim * 2 + 1)])
        )
        max_held_value = 0.25 * total_asset
        
        for i in range(self.stock_dim):
            price = self.state[i + 1]
            held_shares = self.state[self.stock_dim + 1 + i]
            if actions[i] > 0 and price > 0:
                max_buy_shares = max(0, (max_held_value / price) - held_shares)
                # action[i] maps directly to ratio of hmax
                max_action = max_buy_shares / self.hmax
                if actions[i] > max_action:
                    actions[i] = max_action
        # ---------------------------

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
        lambda_1 = 0.1
        lambda_2 = 0.2
        trade_penalty = 0.005 * trades_this_step
        
        raw_reward = returns_pct - (lambda_1 * volatility) - (lambda_2 * drawdown) - trade_penalty
        
        # Clip rewards for stability
        self.reward = float(np.clip(raw_reward, -5.0, 5.0))
        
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
TRAIN_START = "2025-01-01"
TRAIN_END   = "2025-02-28"

INDICATORS = [
    "close_5_sma", "close_20_sma", "rsi_14"
]

TOTAL_TIMESTEPS = 30_000
N_JOBS = 12           # Threads for pandas feature engineering
N_ENVS = 8            # Number of parallel FinRL environments to spawn
CKPT_DIR  = "./logs/checkpoints"
MODEL_DIR = "./trained_models"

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

def train_model(env: VecMonitor, device: str) -> PPO:
    log_section("STEP 6 — PPO TRAINING")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 8 envs * 1024 steps = 8192 total buffer size
    n_steps_per_env = 1024

    model_path = os.path.join(MODEL_DIR, "PPO_finrl_official_multiprocess.zip")
    if os.path.exists(model_path):
        log("📝 Found existing model. Attempting to load for quick continuation...")
        try:
            model = PPO.load(model_path, env=env, device=device)
            # Override entropy coefficient for lower action randomness (Phase 1 constraint)
            model.ent_coef = 0.001
            log("✅ Successfully loaded model weights. Entropy overridden to 0.001.")
        except Exception as e:
            log(f"⚠️ Could not load model (likely dimension mismatch from changed INDICATORS). Starting fresh!\nError: {e}", level="WARN")
            model = None
    else:
        log("No existing model found. Starting fresh!")
        model = None

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate = linear_schedule(3e-4, 1e-5),
            n_steps       = n_steps_per_env, 
            batch_size    = 4096,            
            n_epochs      = 5,               
            gamma         = 0.99,            
            gae_lambda    = 0.95,            
            clip_range    = 0.2,             
            ent_coef      = 0.001,           # Low entropy for exploitation
            vf_coef       = 0.5,             
            max_grad_norm = 0.5,             
            policy_kwargs = dict(
                net_arch=[512, 256],
                activation_fn=torch.nn.ReLU,
                ortho_init=True,
                log_std_init=0.0,            # Standard init
            ),
            verbose       = 1,
            device        = device,
            tensorboard_log="./tensorboard_logs/",
        )

    log(f"Parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    log(f"Training for {TOTAL_TIMESTEPS:,} timesteps | Envs: {N_ENVS} | Steps/Env: {n_steps_per_env}")

    checkpoint_cb = CheckpointCallback(save_freq=50_000 // N_ENVS, save_path=CKPT_DIR, name_prefix="ppo_finrl_official")

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[checkpoint_cb], progress_bar=True)
    
    log(f"Training finished in {(time.time() - t0) / 60:.1f} min.")
    save_path = os.path.join(MODEL_DIR, "PPO_finrl_official_multiprocess")
    model.save(save_path)
    log(f"Model saved → {save_path}.zip")

    return model

# =========================================================
# 6️⃣ EVALUATION (BACKTESTING)
# =========================================================

def evaluate_model(model: PPO, df: pd.DataFrame, env_kwargs: dict):
    log_section("STEP 7 — BACKTESTING MODEL")
    log("Running trained agent over the dataset to compute portfolio return...")
    
    # Create a single Dummy environment for testing
    eval_env = DummyVecEnv([lambda: RiskAwareStockTradingEnv(df=df, **env_kwargs)])
    
    obs = eval_env.reset()
    
    # Action tracking
    all_actions = []
    step_count = 0
    
    # Step through the entire dataframe once
    dones = [False]
    prev_trade_count = 0
    
    # Track portfolio values and trades continuously (DummyVecEnv auto-resets on done!)
    portfolio_values = [100_000.0]
    cumulative_trades = 0
    
    while not dones[0]:
        # Capture state BEFORE step (in case env auto-resets after done)
        env_inst = eval_env.envs[0]
        pre_step_trades = env_inst.trades
        pre_step_portfolio = env_inst.asset_memory[-1] if len(env_inst.asset_memory) > 0 else 100_000
        
        action, _states = model.predict(obs, deterministic=False)
        all_actions.append(action[0].copy())
        obs, rewards, dones, info = eval_env.step(action)
        step_count += 1
        
        # Read metrics IMMEDIATELY (before potential auto-reset on next iteration)
        # Note: DummyVecEnv auto-resets when done=True, so on the done step,
        # envs[0] has ALREADY been reset. We need to grab values before that.
        if not dones[0]:
            env_inst = eval_env.envs[0]
            portfolio_values.append(env_inst.asset_memory[-1])
            cumulative_trades = env_inst.trades
        else:
            # On the terminal step, the env was already reset by auto_reset.
            # Use the last known portfolio value. The FinRL env prints its own
            # episode stats (total_trades, total_cost, etc.) so we rely on 
            # our accumulated tracking.
            # The last portfolio value before reset was tracked in previous iteration.
            pass
        
        # Debug: track trades per step for first 10 steps
        if step_count <= 10:
            log(f"Step {step_count}: cumulative_trades={cumulative_trades}, portfolio=${portfolio_values[-1]:,.2f}")
    
    # Use accumulated data
    total_trades = cumulative_trades
    account_values = portfolio_values
    
    # Compute final metrics from accumulated data
    final_portfolio_value = account_values[-1]
    
    account_arr = np.array(account_values)
    peaks = np.maximum.accumulate(account_arr)
    drawdowns = peaks - account_arr
    max_drawdown = np.max(drawdowns)
    max_drawdown_pct = np.max(drawdowns / peaks) * 100 if len(peaks) > 0 else 0
    
    # Action distribution analysis
    actions_arr = np.array(all_actions)  # shape: (steps, 39)
    scaled_actions = (actions_arr * env_kwargs['hmax']).astype(int)
    
    n_buy = np.sum(scaled_actions > 0)
    n_sell = np.sum(scaled_actions < 0)
    n_hold = np.sum(scaled_actions == 0)
    total_decisions = n_buy + n_sell + n_hold
    pct_nonzero = ((n_buy + n_sell) / total_decisions * 100) if total_decisions > 0 else 0
    
    mean_abs_action = np.mean(np.abs(actions_arr))
    max_abs_action = np.max(np.abs(actions_arr))
    
    log(f"")
    log(f"{'='*50}")
    log(f"  EVALUATION RESULTS")
    log(f"{'='*50}")
    log(f"Final Portfolio Value: ${final_portfolio_value:,.2f}")
    log(f"Return: {((final_portfolio_value / 100_000) - 1) * 100:.2f}%")
    log(f"Max Drawdown: ${max_drawdown:,.2f} ({max_drawdown_pct:.2f}%)")
    log(f"Total Trades: {total_trades}")
    log(f"")
    log(f"  ACTION DISTRIBUTION")
    log(f"Steps evaluated: {step_count}")
    log(f"Buy decisions:  {n_buy} ({n_buy/total_decisions*100:.1f}%)")
    log(f"Sell decisions: {n_sell} ({n_sell/total_decisions*100:.1f}%)")
    log(f"Hold decisions: {n_hold} ({n_hold/total_decisions*100:.1f}%)")
    log(f"Non-zero actions: {pct_nonzero:.1f}%")
    log(f"Mean |action|: {mean_abs_action:.4f}")
    log(f"Max  |action|: {max_abs_action:.4f}")
    log(f"{'='*50}")
    
    # Generate evaluation plot
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Equity curve
        axes[0, 0].plot(account_values, color='#2196F3', linewidth=1.5)
        axes[0, 0].axhline(y=100_000, color='gray', linestyle='--', alpha=0.5, label='Initial')
        axes[0, 0].set_title('Equity Curve')
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].legend()
        
        # Drawdown curve
        axes[0, 1].fill_between(range(len(drawdowns)), drawdowns, color='red', alpha=0.3)
        axes[0, 1].plot(drawdowns, color='red', linewidth=1)
        axes[0, 1].set_title('Drawdown')
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Drawdown ($)')
        
        # Action distribution histogram
        flat_scaled = scaled_actions.flatten()
        non_zero = flat_scaled[flat_scaled != 0]
        if len(non_zero) > 0:
            axes[1, 0].hist(non_zero, bins=50, color='#4CAF50', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title(f'Trade Distribution (non-zero: {len(non_zero):,})')
        axes[1, 0].set_xlabel('Action (shares)')
        axes[1, 0].set_ylabel('Frequency')
        
        # Mean absolute action per step (rolling)
        mean_abs_per_step = np.mean(np.abs(actions_arr), axis=1)
        axes[1, 1].plot(mean_abs_per_step, color='#FF9800', alpha=0.7, linewidth=0.5)
        axes[1, 1].set_title('Mean |Action| per Step')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Mean |Action|')
        axes[1, 1].axhline(y=0.01, color='red', linestyle='--', alpha=0.5, label='Trade threshold (1/hmax)')
        axes[1, 1].legend()
        
        plt.suptitle('Stage 1 — Agent Evaluation Dashboard', fontsize=14, fontweight='bold')
        fig.tight_layout()
        
        plot_path = "stage1_evaluation.png"
        plt.savefig(plot_path, dpi=150)
        log(f"Saved evaluation plot to {plot_path}")
        plt.close(fig)
    except Exception as e:
        log(f"Could not generate plot: {e}", level="WARN")

# =========================================================
# 7️⃣ MAIN
# =========================================================

def main():
    log_section("FINRL (OFFICIAL) MULTIPROCESS PIPELINE — START")
    device = setup_device()

    df = load_data()
    df = downsample_data(df, freq='15min')
    df = clean_data(df)
    df = add_indicators(df)
    df = optimize_memory(df)

    # CRITICAL FOR FINRL: FinRL relies on a continuous integer index aligned to dates
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df["date"].factorize()[0]

    env, env_kwargs = create_vec_envs(df)
    model = train_model(env, device)

    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        log(f"Peak GPU memory used : {peak_mb:.0f} MB")

    # Run the backtest
    evaluate_model(model, df, env_kwargs)

    log_section("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()