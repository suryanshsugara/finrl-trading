# 📈 FinRL Trading Pipeline — Final Submission

This project implements a multi-stage Reinforcement Learning pipeline for stock trading using **FinRL** and **Stable-Baselines3**.

## 🏗 Project Structure

- `config.py`: Centralized configuration for tickers, paths, and timelines.
- `1_Data_Preparation.py`: Pipeline for fetching data from Fyers API and building the SQLite database.
- `2_Train_A2C.py`: Stage 1: Initial training using the A2C algorithm.
- `3_Train_PPO_Initial.py`: Stage 2: Switching to PPO with custom risk-aware environments.
- `4_Train_PPO_Refinement.py`: Stage 2: Retraining with Hyperparameter Grid Screening and 500k-step refinement.
- `requirements.txt`: Python dependencies required to run the pipeline.

## 🚀 Getting Started

### 1. Installation
Install the necessary dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configuration
Open `config.py` and update your FYERS API credentials:
```python
CLIENT_ID = "YOUR_CLIENT_ID"
SECRET_KEY = "YOUR_SECRET_KEY"
```

### 3. Execution Order

#### Step 1: Data Collection
Run the data preparation script to fetch 5 years of historical 1-minute data and merge it into a local database.
```bash
python 1_Data_Preparation.py
```

#### Step 2: A2C Training
Train the initial baseline model.
```bash
python 2_Train_A2C.py
```

#### Step 3: PPO Transition
Switch to PPO and train with the `RiskAwareStockTradingEnv`.
```bash
python 3_Train_PPO_Initial.py
```

#### Step 4: Multi-Phase Refinement
Execute the final stage: a 2-phase training process with hyperparameter screening and a 500,000-step refinement.
```bash
python 4_Train_PPO_Refinement.py
```

## 📊 Monitoring
You can monitor training progress using Tensorboard:
```bash
tensorboard --logdir ./logs/tensorboard_logs/
```

## 🛠 Features
- **Parallel Environments**: Used `SubprocVecEnv` for faster training.
- **Risk-Aware Reward**: Includes drawdown penalties and Sharpe-style returns.
- **State Normalization**: Ensures technical indicators are within optimal ranges for Deep Neural Networks.
- **Automated Checkpointing**: Model weights are saved periodically during training.
