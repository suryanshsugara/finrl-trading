# FinRL Multi-Asset AI Trading System
### Reinforcement Learning Agent for Indian Equity Markets

<div align="center">

**Group 9 · Stage 2 Final Report**

*Training Period: 2021 – 2024 · Evaluation: 2025 – 2026*

*Framework: FinRL + Stable-Baselines3 + PyTorch*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.x-green)](https://stable-baselines3.readthedocs.io/)
[![FinRL](https://img.shields.io/badge/FinRL-0.3.7-purple)](https://github.com/AI4Finance-Foundation/FinRL)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Data & Portfolio Construction](#-data--portfolio-construction)
3. [FinRL Framework Architecture](#-finrl-framework-architecture)
4. [Training Pipeline](#-training-pipeline)
5. [Results & Performance](#-results--performance)
6. [Risk Analysis & Comparative Metrics](#-risk-analysis--comparative-metrics)
7. [Live Demo Simulation](#-live-demo-simulation)
8. [Project Evolution](#-project-evolution)
9. [Repository Structure](#-repository-structure)
10. [Setup & Usage](#-setup--usage)
11. [Future Work](#-future-work)

---

## 🎯 Project Overview

This repository contains the complete workflow, environments, and trained models for an advanced reinforcement learning trading agent built on the **FinRL** framework. The project aims to algorithmically trade a portfolio of **24–39 NSE-listed assets** using deep continuous-action policies trained on 2021–2024 historical market data and evaluated on fully out-of-sample 2025–2026 data.

### 🏆 Key Results at a Glance

| Metric | A2C Agent | PPO OOS | Benchmark |
|--------|-----------|---------|-----------|
| **Total Return** | **+16.94%** | +5.36% | +7.85% |
| **Sharpe Ratio** | **0.88** | 0.74 | 0.66 |
| **Max Drawdown** | −5.63% | — | — |
| **Live Demo Return** | — | **+6.06%** | — |
| **Live Demo Sharpe** | — | 0.39 | — |

---

## 📊 Data & Portfolio Construction

The trading universe comprises **24 NSE-listed equities** spanning six sectors: Diversified, Banking, Materials, Consumer, Energy, and IT. Raw tick-level data was sourced from a 751 MB SQLite database (`market_data.db`), loaded via SQLAlchemy with date-range filtering, and downsampled into **15-minute continuous candles** — balancing intraday granularity with training tractability.

<div align="center">
<img src="docs/images/sector_composition.png" alt="Portfolio Sector Composition" width="600"/>

*Figure 1.2 — Portfolio sector composition across 24 NSE stocks. The Diversified cluster (33%, 8 stocks) provides broad market exposure, while Banking (21%) and three equally-weighted defensive sectors — Materials, Consumer, and Energy (12% each) — ensure cross-sector risk distribution. IT (8%) rounds out the universe.*
</div>

### 1.1 Data Preprocessing Pipeline

Raw market data underwent a **multi-stage preprocessing pipeline** before being presented to the RL environment:

- **Ragged alignment**: MultiIndex grid operations with forward-fill and backward-fill ensured no gaps in the state representation
- **Parallel indicator computation**: 12 Joblib workers computed 8 technical indicators concurrently across all tickers
- **Memory optimisation**: Float32 casting and NaN/Inf scrubbing reduced RAM footprint for large-scale simulation

<div align="center">
<img src="docs/images/data_pipeline.png" alt="Data Preprocessing Pipeline" width="700"/>

*Figure 4.1 — Data preprocessing pipeline from raw SQLite database to FinRL environment. Each stage is sequentially dependent: SQLAlchemy date-filtered loading → ragged alignment → parallel indicator computation across 12 Joblib workers. Output: a clean `(state_space=241, n_stocks=24)` dataset ready for gymnasium-compatible environment ingestion.*
</div>

### 1.2 Technical Indicator Signal Landscape

Eight technical indicators were computed for every stock in the universe: **MACD, Bollinger Bands (upper/lower), RSI-30, CCI-30, DX-30, SMA-30, SMA-60**. The heatmap below reveals substantial cross-indicator and cross-stock heterogeneity, confirming that the feature set provides genuinely independent signal dimensions to the neural network policy.

<div align="center">
<img src="docs/images/indicator_heatmap.png" alt="Technical Indicator Heatmap" width="700"/>

*Figure 3.3 — Technical indicator signal heatmap for 8 representative stocks. Each cell shows the normalised signal value (−1 to +1) for a given indicator-stock pair. Green cells indicate bullish conditions, red cells bearish. The diversity of cell colours across both axes confirms that each indicator contributes unique signal information.*
</div>

---

## 🏗️ FinRL Framework Architecture

FinRL organises the trading system into **three cleanly separated abstraction layers**, enabling modular experimentation without coupling data engineering to policy logic.

<div align="center">
<img src="docs/images/finrl_architecture.png" alt="FinRL Three-Layer Architecture" width="700"/>

*Figure 2.3 — FinRL three-layer architecture. The **Application Layer** handles data ingestion, feature engineering, backtesting, and dashboard visualisation. The **Agent Layer** encapsulates the RL policy (A2C/PPO) with its hyperparameter configuration. The **Environment Layer** wraps the custom `RiskAwareStockTradingEnv` gymnasium environment that computes observations, rewards, and termination conditions.*
</div>

### Custom `RiskAwareStockTradingEnv`

Our custom environment extends FinRL's base `StockTradingEnv` with three critical innovations:

| Feature | Implementation |
|---------|---------------|
| **Sharpe-style reward** | Rolling 30-step PnL normalised by local volatility |
| **Activity bonus** | +0.05 per step when any non-zero action is executed (counters Hold singularity) |
| **State normalisation** | Cash ÷ `initial_amount`, prices ÷ 10,000, holdings ÷ `hmax`, indicators clipped to [−1, 1] |

---

## 🔧 Training Pipeline

### A2C Baseline → PPO Upgrade

The project began with **A2C** as a theoretical baseline before migrating to **PPO** to overcome two critical limitations:

1. **Sample inefficiency** — A2C required massive data volumes to converge on stable policies
2. **Policy degradation** — Catastrophic policy drops during training spikes due to unconstrained gradient updates

PPO's **clipped surrogate objective** prevents overly large, destructive policy updates, ensuring monotonic performance improvement and mathematically safer exploration bounds.

### PPO Training Configuration

```
Policy:         MlpPolicy [512, 256] · ReLU · Orthogonal Init
Environments:   8 × SubprocVecEnv (parallel rollouts)
Steps/Rollout:  32,768 (8 envs × 4,096 steps each)
Batch Size:     256 · n_epochs=10
Learning Rate:  Grid search over {1e-4, 3e-4, 5e-5}
Gamma:          Grid search over {0.99, 0.95}
Clip Range:     Grid search over {0.1, 0.2, 0.3}
Entropy Coef:   0.01 (fixed)
Reward Scaling: 1e-4
```

<div align="center">
<img src="docs/images/ppo_training_flowchart.png" alt="PPO Training Flowchart" width="650"/>

*Figure 4.4 — PPO training pipeline flowchart. The loop initialises with a [512, 256] MLP and runs until 500,000 steps. At each iteration, 32,768 steps are collected across 8 parallel environments, GAE advantage estimation is applied, and the policy is updated via clipped PPO loss with value function and entropy regularisation.*
</div>

### Training Reward Curves: PPO vs A2C

<div align="center">
<img src="docs/images/training_reward_curves.png" alt="Training Reward Curves" width="700"/>

*Figure 4.4(b) — Training reward curves: PPO (blue, 500k steps) vs A2C (red, 200k steps). PPO demonstrates **stable monotonic improvement**, reaching mean episode rewards above +1,500 by 300k steps. A2C shows characteristic high-variance spikes and occasional policy collapses, confirming PPO's superiority for this continuous-action, multi-asset environment.*
</div>

### Stage 2: Six-Model Hyperparameter Grid

To maximise the probability of finding a robust policy, Stage 2 launched a **six-configuration parallel grid**:

| Model | LR | Gamma | Clip | Phase 1 Result |
|-------|----|-------|------|----------------|
| `m01_lr1e4_g99_c02` | 1e-4 | 0.99 | 0.2 | Top 3 ✅ |
| `m02_lr3e4_g99_c02` | 3e-4 | 0.99 | 0.2 | Top 3 ✅ |
| `m03_lr5e5_g99_c01` | 5e-5 | 0.99 | 0.1 | Top 3 ✅ |
| `m04_lr1e4_g95_c03` | 1e-4 | 0.95 | 0.3 | Screened out |
| `m05_lr3e4_g95_c01` | 3e-4 | 0.95 | 0.1 | Screened out |
| `m06_lr5e5_g95_c02` | 5e-5 | 0.95 | 0.2 | Screened out |

### 🧠 The Deterministic Risk-Aware Ensemble

The core breakthrough of Stage 2. Rather than relying on a single partially-converged model, we designed a **multi-model ensemble with dynamic drawdown filtering**:

1. **Averaged Determinism**: Top-3 model weight snapshots loaded simultaneously. At every market tick, all three predict actions independently; outputs are averaged — smoothing variance and eliminating isolated hallucination behaviours.
2. **Dynamic Drawdown Post-Filter**: A rigorous safety overlay completely external to the neural network weights:
   - **Drawdown > 10%** → Buy actions slashed **50%** (exposure cool-down)
   - **Drawdown > 20%** → All buy actions clamped to **0** (structural halt)

---

## 📈 Results & Performance

### A2C Agent: Out-of-Sample Evaluation (Jun 2025 – Jan 2026)

The A2C agent achieved a cumulative return of **+16.94%**, more than doubling the equal-weighted benchmark return of **+7.85%** across 170 trading days.

<div align="center">
<img src="docs/images/cumulative_return_a2c_vs_benchmark.png" alt="Cumulative Return A2C vs Benchmark" width="750"/>

*Figure 6.1 — Cumulative return comparison: AI agent (blue, +16.94%) vs equal-weighted benchmark (orange dashed, +7.85%) across 170 trading days (Jun 2025 – Jan 2026). The agent builds a decisive lead from day 30 onward, compounding it through mid-evaluation before a brief consolidation.*
</div>

### Portfolio Value Evolution

<div align="center">
<img src="docs/images/portfolio_value_evolution.png" alt="Portfolio Value Evolution" width="750"/>

*Figure 5.x — Absolute portfolio value for the RL agent (blue) vs equal-weighted benchmark (orange) from June 2025 to January 2026. The agent consistently holds a higher absolute portfolio value from mid-July onwards, with the gap widening steadily through the evaluation window — confirming outperformance is driven by active signal capture, not benchmark drift.*
</div>

### PPO Out-of-Sample Test: February 2026

A focused 9-day OOS test on **completely unseen, near-term market data** demonstrates the PPO agent's generalisability.

<div align="center">
<img src="docs/images/ppo_oos_feb2026.png" alt="PPO OOS February 2026" width="700"/>

*Figure 6.4 — PPO agent (+5.36%, blue) vs benchmark (+1.20%, orange) during the February 2026 out-of-sample test window (9 trading days). The agent builds a strong lead in days 1–8 before a single-day reversion on day 9, finishing at a 4.16-percentage-point margin above the benchmark.*
</div>

---

## 🛡️ Risk Analysis & Comparative Metrics

### 6.1 Drawdown Profile

<div align="center">
<img src="docs/images/drawdown_profile.png" alt="Drawdown Profile" width="750"/>

*Figure 6.3 — Portfolio drawdown curve across 160 trading days. Maximum drawdown was **−5.63%** (dashed reference line), occurring near day 100. Both drawdown episodes recovered within 15–20 days, and the portfolio spent the majority of the evaluation window at drawdown levels below −1% — indicating effective risk management.*
</div>

### 6.2 Sharpe Ratio Comparison

<div align="center">
<img src="docs/images/sharpe_comparison.png" alt="Sharpe Ratio Comparison" width="600"/>

*Figure 6.5 — Sharpe ratio comparison across three strategies: **A2C Agent (0.88, blue)**, Equal-Weighted Benchmark (0.66, grey), and PPO Out-of-Sample (0.74, teal). The dashed line marks the professional fund management threshold of 1.0. The A2C agent achieves the highest risk-adjusted return, outperforming the passive benchmark by **0.22 Sharpe points**.*
</div>

### 6.3 Total Return Summary

<div align="center">
<img src="docs/images/total_return_summary.png" alt="Total Return Summary" width="650"/>

*Figure 6.6 — Total return across all strategies. The A2C agent (16.94%) generates returns **more than double** the equal-weighted benchmark (7.85%), confirming that the agent learns economically meaningful allocation signals. PPO OOS (5.36%) and paper trading (0.26%) provide additional reference points spanning the passive-to-active performance spectrum.*
</div>

### 6.4 Stock-Wise Allocation Returns

<div align="center">
<img src="docs/images/stock_wise_returns.png" alt="Stock-wise Returns" width="750"/>

*Figure 6.7 — Stock-wise agent returns vs the 7.85% equal-weighted benchmark (orange dashed). Bars are colour-coded by tier: **dark blue (>15%)**, teal (10–15%), amber (<10%). Banking sector stocks — BAJFINANCE (24.6%), SBIN (22.1%), ICICIBANK (21.4%), AXISBANK (19.7%), HDFCBANK (18.2%) — dominate the top returns. 11 of 15 displayed stocks beat the benchmark.*
</div>

### 6.5 Episode Reward Distribution: PPO vs A2C

<div align="center">
<img src="docs/images/episode_reward_distribution.png" alt="Episode Reward Distribution" width="700"/>

*Figure 6.8 — Episode reward distribution: PPO (blue, mean 1,702) vs A2C (red/pink, mean 1,015). PPO episodes are **right-skewed and tightly concentrated** with few negative occurrences — evidence of stable, consistent policy behaviour. A2C exhibits a much wider spread with substantial mass in the negative reward region, confirming that unconstrained gradient updates produce higher policy variance.*
</div>

### 6.6 Rolling Sharpe Ratio (30-Day Window)

<div align="center">
<img src="docs/images/rolling_sharpe.png" alt="Rolling Sharpe Ratio" width="750"/>

*Figure 6.10 — 30-day rolling Sharpe ratio: agent (blue) vs equal-weighted benchmark (orange dashed). The green dotted line marks the professional fund management threshold of 1.0. The agent's rolling Sharpe **exceeds 1.0 for ~40% of the evaluation window** (approximately days 55–125) — a result considered commercially viable for an algorithmic strategy. The benchmark's rolling Sharpe remains persistently below 0.7.*
</div>

---

## 🚀 Live Demo Simulation

The `demo_live_trading.py` module converts the trained ensemble weights into a **streaming simulation** that processes market data chronologically, mimicking real-world deployment over a $1,000 demo account.

<div align="center">
<img src="docs/images/live_demo_terminal.png" alt="Live Demo Terminal Output" width="800"/>

*Live demo simulation running against 2025–2026 out-of-sample data. The terminal confirms successful ensemble inference, drawdown filter activations at configurable thresholds, and per-step trade logging across the 39-asset portfolio.*
</div>

### Live Demo Final Metrics

```
════════════════════════════════════════
    LIVE DEMO FINAL METRICS
════════════════════════════════════════
Total Portfolio Value : $1,060.57
Total Return (PnL)    : +6.06%
Sharpe Ratio          : 0.386
Maximum Drawdown      : 19.2%
Total Trades Executed : 158,736
════════════════════════════════════════
```

The system safely neutralised negative market drifts at its configured drawdown thresholds, producing a **defensive, mathematically sound trading curve** suited for academic and pre-production evaluation. The architecture is deployment-ready: the sequential streaming loop maps directly to Alpaca or Interactive Brokers WebSocket feeds.

---

## 🔄 Project Evolution

### Phase 1: A2C Baseline
Established using **Advantage Actor-Critic (A2C)** for a continuous-control baseline across the multi-asset portfolio.

**Limitations encountered:**
- Sample inefficiency — massive data volumes required for stable convergence
- Policy degradation — catastrophic drops from unconstrained gradient updates

### Phase 2: PPO Migration
Migrated to **Proximal Policy Optimization (PPO)** for its clipped surrogate objective and guaranteed monotonic improvement bounds.

**Key challenge — "The Hold Singularity":**
Early PPO deployments discovered that doing *nothing* (predicting `0` for all assets) yielded a safe reward curve. Solved by:
- **Activity bonus**: +0.05 per step for non-zero actions
- **Entropy regularisation**: `ent_coef=0.01` to maintain exploration
- **State normalisation**: Inputs bounded to prevent neural network saturation

### Phase 3: Stage 2 Ensemble
A six-model hyperparameter grid, two-phase training protocol (200k screening → 1M refinement), and deterministic ensemble averaging with dynamic drawdown post-filtering.

---

## 📁 Repository Structure

```
FinRL-Trading/
├── 📊 Data & Preprocessing
│   ├── market_data.db              # 751 MB SQLite: 39 NSE stocks, tick-level
│   ├── data/stage2_splits/         # Cached train/test DataFrames
│   └── merge_data.py               # Data pipeline utilities
│
├── 🤖 Training Scripts
│   ├── train_ppo_stage2.py         # Stage 2 six-model grid + ensemble training
│   ├── train_ppo.py                # PPO baseline training
│   ├── train_a2c.py                # A2C baseline training
│   └── FinRL_Trading_Submission/   # Clean submission pipeline (numbered scripts)
│       ├── 1_Data_Preparation.py
│       ├── 2_Train_A2C.py
│       ├── 3_Train_PPO_Initial.py
│       └── 4_Train_PPO_Refinement.py
│
├── 🏆 Trained Models
│   ├── best_model_stage2.zip       # Ensemble proxy model
│   └── trained_models/stage2/      # Checkpoint snapshots (m01–m03)
│
├── 📈 Evaluation & Demo
│   ├── demo_live_trading.py        # $1,000 live streaming simulation
│   ├── backtest_ppo.py             # Full backtest harness
│   ├── fast_ensemble_eval.py       # Rapid ensemble evaluation
│   └── generate_report.py          # Metrics report generator
│
├── 📸 Results & Visualisations
│   ├── docs/images/                # All figures from the final report
│   ├── final results ppo/          # PPO OOS equity curves
│   └── finrl_final.html            # Interactive evaluation dashboard
│
└── 📦 Configuration
    ├── requirements-ppo.txt
    └── requirements-a2c.txt
```

---

## ⚙️ Setup & Usage

### Prerequisites
```bash
# Install core dependencies
pip install torch stable-baselines3 finrl stockstats sqlalchemy
pip install pandas numpy matplotlib joblib gymnasium
```

### Run the Live Demo
```bash
python demo_live_trading.py
```
This loads the ensemble model checkpoints, runs a chronological simulation of the 2025–2026 test set, prints live `[LIVE TICK]` updates every 500 steps, and saves:
- `trained_models/stage2/demo_live_trades.csv` — Full step-by-step trade log
- `trained_models/stage2/demo_live_equity.png` — Equity curve with risk-filter annotations

### Run Full Stage 2 Training
```bash
python train_ppo_stage2.py
```
> ⚠️ Requires a GPU with ≥6 GB VRAM for reasonable training time. Full 1M-step convergence takes ~8–12 hours on an NVIDIA RTX-class GPU.

### Run Backtest
```bash
python backtest_ppo.py
```

---

## 🔮 Future Work

**1. Full 1M+ Step Convergence**
The Stage 2 ensemble was constructed from ~200k-step partial checkpoints due to CPU-bound compute constraints. Allowing all six configurations to train to full convergence on dedicated tensor cores would eliminate post-network drawdown filtering, enabling the policy itself to learn organic risk management.

**2. SAC / TD3 Alternatives**
PPO operates under on-policy constraints that limit sample efficiency. Transitioning to **Soft Actor-Critic (SAC)** or **Twin Delayed DDPG (TD3)** would leverage the large 15-minute chronological dataset more efficiently via experience replay — potentially improving convergence speed by 3–5× on the same hardware.

**3. Live Deployment**
The `demo_live_trading.py` architecture demonstrates a complete conversion sequence from Pandas simulation matrices to live sequential market streams. This component is functionally ready to connect to **Alpaca** or **Interactive Brokers WebSocket** feeds for immediate forward testing under real market microstructure conditions.

**4. Extended Universe**
The current 24–39 asset universe could be extended to the full **NSE 500** with additional feature engineering (order book depth, news sentiment, macro factors), providing richer state representations and broader diversification benefits for the RL agent.

---

<div align="center">

**FinRL · Group 9 · Stage 2 Final Report**

*Built on [FinRL](https://github.com/AI4Finance-Foundation/FinRL) + [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) + [PyTorch](https://pytorch.org/)*

</div>
