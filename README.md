<div align="center">

# 🧠 FinRL Trading

### **AI-Powered Multi-Asset Trading with Risk-Aware Reinforcement Learning**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Stable Baselines3](https://img.shields.io/badge/SB3-PPO%20%7C%20A2C-00C853?style=for-the-badge)](https://stable-baselines3.readthedocs.io)
[![Alpaca](https://img.shields.io/badge/Alpaca-Live%20Trading-FFC107?style=for-the-badge)](https://alpaca.markets)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)

<br/>

> **A production-grade quantitative trading platform** that combines deep reinforcement learning with systematic risk management to trade a 39-asset portfolio. Built on the FinRL framework with custom risk-aware environments, ensemble model inference, and live trading capabilities via Alpaca Markets.

<br/>

```
📈 +6.06% Total Return  •  📊 0.386 Sharpe Ratio  •  🛡️ 19.2% Max Drawdown  •  🔄 158,736 Trades
```

---

</div>

## 🏗️ Architecture

```mermaid
graph TB
    subgraph Data Pipeline
        A[("📦 Market Data<br/>SQLite DB")] --> B["🔄 Data Processor<br/>15-min OHLCV"]
        B --> C["📊 Technical Indicators<br/>MACD, RSI, Bollinger, CCI"]
        C --> D["🧹 Clean & Normalize<br/>Multi-asset alignment"]
    end

    subgraph Training Pipeline
        D --> E["🎮 Risk-Aware Env<br/>Custom StockTradingEnv"]
        E --> F["🧠 PPO Agent<br/>MlpPolicy [512,256]"]
        F -->|Phase 1: 200k steps| G["🏅 Model Screening<br/>6 hyperparameter configs"]
        G -->|Top 3 advance| H["🚀 Phase 2: 1M steps<br/>Full convergence"]
    end

    subgraph Inference & Risk Layer
        H --> I["🤖 Ensemble Engine<br/>Top-3 model averaging"]
        I --> J{"📉 Drawdown<br/>Check"}
        J -->|"DD < 10%"| K["✅ Full Signal"]
        J -->|"10% < DD < 20%"| L["⚠️ 50% Buy Reduction"]
        J -->|"DD > 20%"| M["🛑 Buy Halt"]
    end

    subgraph Execution
        K & L & M --> N["💹 Trade Executor<br/>Alpaca Markets API"]
        N --> O["📋 Performance Analyzer<br/>Real-time metrics"]
    end

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#16213e,stroke:#0f3460,color:#fff
    style I fill:#0f3460,stroke:#533483,color:#fff
    style N fill:#533483,stroke:#e94560,color:#fff
```

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🤖 Deep RL Trading
- **PPO with custom risk-aware environment** — Sharpe-optimized reward function with anti-inactivity bonuses
- **Two-phase training pipeline** — 200k screening → 1M refinement with early stopping
- **6-model hyperparameter grid search** — Automated selection of top performers
- **Ensemble inference** — Top-3 model averaging for variance reduction

</td>
<td width="50%">

### 🛡️ Risk Management
- **Dynamic drawdown post-filtering** — Programmatic safety overlay outside neural network weights
- **10% DD threshold** → 50% buy signal reduction
- **20% DD threshold** → Complete buy halt
- **Normalized observations** — Prevents neural network saturation with bounded `[-1, 1]` inputs

</td>
</tr>
<tr>
<td width="50%">

### 📊 Data & Analytics
- **Multi-source data pipeline** — FMP, Yahoo Finance, WRDS integration
- **8 technical indicators** — MACD, Bollinger Bands, RSI, CCI, DX, SMA(30/60)
- **15-minute OHLCV candles** — Intelligent downsampling from raw tick data
- **LLM-powered sentiment** — Optional OpenAI integration for news analysis

</td>
<td width="50%">

### 🚀 Production Ready
- **Live trading via Alpaca** — Paper & live market execution
- **Multi-account support** — Manage multiple trading accounts
- **Streamlit dashboard** — Real-time portfolio monitoring
- **Docker deployment** — One-command production setup
- **Pydantic config** — Type-safe, env-based configuration

</td>
</tr>
</table>

---

## 📂 Project Structure

```
FinRL-Trading/
├── 📁 src/                          # Core application source
│   ├── 📁 config/
│   │   └── settings.py              # Pydantic settings (env-based, type-safe)
│   ├── 📁 data/
│   │   ├── data_fetcher.py          # Multi-source data acquisition (FMP, Yahoo)
│   │   ├── data_processor.py        # Feature engineering & cleaning
│   │   ├── data_store.py            # SQLite/PostgreSQL persistence layer
│   │   └── trading_calendar.py      # Market hours & calendar utilities
│   ├── 📁 strategies/
│   │   ├── rl_model.py              # RL model wrapper & inference
│   │   ├── ml_strategy.py           # ML-based trading strategies
│   │   ├── execution_engine.py      # Order generation & position sizing
│   │   ├── fundamental_portfolio_drl.py  # DRL portfolio optimizer
│   │   ├── base_signal.py           # Signal base classes
│   │   ├── tsmomsignal.py           # Time-series momentum signals
│   │   └── universe_manager.py      # Stock universe selection
│   ├── 📁 trading/
│   │   ├── alpaca_manager.py        # Alpaca API integration & multi-account
│   │   ├── trade_executor.py        # Order execution & lifecycle
│   │   └── performance_analyzer.py  # Portfolio analytics & reporting
│   ├── 📁 web/
│   │   ├── app.py                   # Streamlit dashboard application
│   │   └── components.py            # Reusable UI components
│   └── main.py                      # Application entry points
│
├── 📁 A2C/                          # Legacy A2C baseline implementation
│   ├── train_a2c.py                 # A2C training script
│   └── backtest_a2c.py              # A2C backtesting
│
├── 🧠 train_ppo.py                  # Stage 1: PPO training pipeline
├── 🚀 train_ppo_stage2.py           # Stage 2: Multi-model grid + ensemble
├── 📈 backtest_ppo.py               # Comprehensive backtesting engine
├── 🎯 fast_ensemble_eval.py         # Ensemble evaluation with risk overlays
├── 📊 generate_report.py            # Automated report generation
├── 💹 demo_live_trading.py          # Live trading demonstration
│
├── 🐳 Dockerfile                    # Container build configuration
├── 🐳 docker-compose.yml            # Multi-service orchestration
├── ⚙️ setup.py                      # Package installation
├── 📋 requirements-ppo.txt          # PPO-specific dependencies
├── 📋 requirements-a2c.txt          # A2C-specific dependencies
├── 📄 .env.example                  # Environment variable template
└── 📄 LICENSE                       # Apache 2.0
```

---

## 🏆 Performance Results

### Out-of-Sample Test Performance (2025–2026)

The **Deterministic Risk-Aware Ensemble** achieved these results on completely unseen market data:

| Metric | Value | Description |
|:---|:---:|:---|
| 💰 **Total Return** | **+6.06%** | Net portfolio growth over test period |
| 📊 **Sharpe Ratio** | **0.386** | Risk-adjusted return metric |
| 📉 **Max Drawdown** | **19.2%** | Largest peak-to-trough decline |
| 🔄 **Total Trades** | **158,736** | Active decisions across 39 assets |
| 💵 **Starting Capital** | $1,000 | Simulated initial investment |

### Training Evolution

```
Phase 1: Screening ──────────────────────────────────────────
  ├── 6 PPO configs × 200k steps each
  ├── Early stopping on weak performers (Sharpe < -0.5)
  └── Top 3 models selected by Sharpe + Drawdown ranking

Phase 2: Refinement ──────────────────────────────────────────
  ├── Top 3 models → 1M timesteps each
  ├── Full evaluation: deterministic + stochastic
  └── Overfit check: TRAIN vs TEST comparison

Ensemble: Risk-Aware Inference ──────────────────────────────
  ├── Top-3 model action averaging
  ├── 10% DD → 50% buy reduction
  └── 20% DD → complete buy halt
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11+**
- **CUDA GPU** (recommended) or CPU
- **Alpaca Markets account** (for live trading)

### Installation

```bash
# Clone the repository
git clone https://github.com/suryanshsugara/finrl-trading.git
cd finrl-trading

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -e ".[all]"

# Or install specific components
pip install -e ".[ml]"    # ML/RL dependencies
pip install -e ".[web]"   # Dashboard dependencies
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit with your credentials
# Required: Alpaca API keys (for live trading)
# Optional: FMP API key (for data), OpenAI key (for sentiment)
```

> ⚠️ **Never commit your `.env` file.** All sensitive credentials are loaded from environment variables via Pydantic settings.

### Quick Start

```bash
# 1. Train a PPO model (Stage 1)
python train_ppo.py

# 2. Run Stage 2 multi-model training & ensemble
python train_ppo_stage2.py

# 3. Backtest the trained model
python backtest_ppo.py

# 4. Run ensemble evaluation with risk overlays
python fast_ensemble_eval.py

# 5. Generate performance report
python generate_report.py

# 6. Launch the Streamlit dashboard
streamlit run src/web/app.py

# 7. Demo live trading (paper mode)
python demo_live_trading.py
```

### Docker Deployment

```bash
# Development
docker-compose up -d finrl-trading

# Production (with PostgreSQL + Redis)
docker-compose --profile production up -d
```

---

## 🧠 Technical Deep Dive

### The Journey: A2C → PPO → Ensemble

<details>
<summary><b>📖 Click to expand full technical narrative</b></summary>

#### 1. The Initial Baseline: A2C

The project began with **Advantage Actor-Critic (A2C)** as a baseline for continuous portfolio control. While A2C provided a solid theoretical foundation, it struggled with:
- **Sample Efficiency** — Required massive data volumes for convergence
- **Policy Degradation** — Catastrophic drops during training spikes due to hyperparameter sensitivity

#### 2. Transition to PPO

**Proximal Policy Optimization (PPO)** was adopted for its clipped surrogate objective, which prevents destructively large policy updates and ensures monotonic performance improvement.

#### 3. Overcoming the "Hold" Singularity

Early PPO deployments encountered a critical challenge: the agent learned that **doing nothing** (predicting `0` for all assets) yielded a safe reward curve, completely bypassing market risk.

**Solutions implemented:**
- **Activity bonuses** — `+0.05` reward per step for non-zero actions
- **Aggressive state normalization** — Inputs bounded to `[-1, 1]` to prevent NN saturation
- **Entropy tuning** — Raised `ent_coef` to force exploration beyond local minima

#### 4. The Risk-Aware Ensemble Innovation

Rather than relying on a single under-trained model, we designed a dual-layer system:
1. **Averaged Determinism** — Top-3 PPO models predict independently at each timestep; actions are averaged to smooth variance
2. **Dynamic Drawdown Filtering** — A programmatic safety overlay completely outside the neural network:
   - **10% DD** → Buy actions slashed by 50%
   - **20% DD** → All buys clamped to 0 (halt)

</details>

### Risk-Aware Environment

```python
# Custom reward function (simplified)
reward = (
    pnl_scaled           # Portfolio P&L (×10 scaling)
    - 0.01 × drawdown    # Drawdown penalty
    + 0.05 × sharpe      # Rolling Sharpe bonus
    + activity_bonus      # +0.05 if trades executed
)
```

### Hyperparameter Grid

| Model | Learning Rate | Gamma | Clip Range |
|:---|:---:|:---:|:---:|
| m01 | 1e-4 | 0.99 | 0.2 |
| m02 | 3e-4 | 0.99 | 0.2 |
| m03 | 5e-5 | 0.99 | 0.1 |
| m04 | 1e-4 | 0.95 | 0.3 |
| m05 | 3e-4 | 0.95 | 0.1 |
| m06 | 5e-5 | 0.95 | 0.2 |

**Fixed:** `ent_coef=0.01` · `net_arch=[512, 256]` · `n_epochs=10` · `gae_lambda=0.95`

---

## 🔌 Integrations

| Service | Purpose | Required? |
|:---|:---|:---:|
| [Alpaca Markets](https://alpaca.markets/) | Live/paper trading execution | For trading |
| [FMP](https://financialmodelingprep.com/) | High-quality financial data | Optional |
| [Yahoo Finance](https://finance.yahoo.com/) | Free market data fallback | Built-in |
| [OpenAI](https://openai.com/) | News sentiment analysis | Optional |
| [WRDS](https://wrds-www.wharton.upenn.edu/) | Academic financial data | Optional |

---

## 🔮 Future Roadmap

- [ ] **Full 1M+ step convergence** — Dedicated GPU training for organic risk handling
- [ ] **SAC / DDPG alternatives** — Off-policy methods for improved sample efficiency
- [ ] **Live WebSocket feeds** — Real-time Alpaca/IBKR streaming integration
- [ ] **Multi-market support** — Extend beyond US equities to crypto & forex
- [ ] **Attention-based policies** — Transformer architectures for temporal patterns

---

## 📜 License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using [FinRL](https://github.com/AI4Finance-Foundation/FinRL) · [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) · [PyTorch](https://pytorch.org)**

<sub>⭐ Star this repo if you find it useful!</sub>

</div>
