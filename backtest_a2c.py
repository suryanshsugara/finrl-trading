import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from stockstats import StockDataFrame as Sdf
from stable_baselines3 import A2C
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.plot import backtest_stats

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_PATH = "trained_models/A2C_final_optimized_2026"
DATA_PATH = 'merged_sorted_by_company.csv'
TEST_START = '2025-06-01'
TEST_END   = '2026-01-13'
INDICATORS = ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"]

# ==========================================
# 2. FEATURE ENGINEERING (Must match Training)
# ==========================================
def clean_and_fill_data(df):
    print('\n🧹 Cleaning "Ragged" Data...')
    unique_dates = df.date.unique()
    unique_tics = df.tic.unique()
    full_idx = pd.MultiIndex.from_product([unique_dates, unique_tics], names=['date', 'tic'])
    df = df.set_index(['date', 'tic']).reindex(full_idx)
    df = df.ffill().bfill().reset_index()
    return df

def custom_feature_engineering(df, indicators):
    print("🛠 Calculating Technical Indicators...")
    processed_dfs = []
    for ticker in df['tic'].unique():
        temp_df = df[df['tic'] == ticker].copy()
        stock_df = Sdf.retype(temp_df.copy())
        for indicator in indicators:
            _ = stock_df[indicator]
        temp_df = pd.DataFrame(stock_df)
        if 'date' not in temp_df.columns:
            temp_df = temp_df.reset_index()
        temp_df['tic'] = ticker
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'tic'] + indicators
        temp_df = temp_df[required_cols]
        processed_dfs.append(temp_df)
    final_df = pd.concat(processed_dfs, ignore_index=True)
    return final_df.sort_values(by=['date', 'tic']).reset_index(drop=True)

# ==========================================
# 3. BACKTEST EXECUTION
# ==========================================
def run_backtest():
    print(f"\n" + "="*50)
    print(f"📈 STARTING EVALUATION: {TEST_START} to {TEST_END}")
    print("="*50)

    # Load and process data
    print("⏳ Loading and Processing Data...")
    df = pd.read_csv(DATA_PATH)
    test_df = df[(df.date >= TEST_START) & (df.date <= TEST_END)]
    
    test_df = clean_and_fill_data(test_df)
    test_df = custom_feature_engineering(test_df, INDICATORS)
    
    # Fixes KeyError 0 and Indexing
    test_df = test_df.fillna(0).replace(np.inf, 0)
    test_df = test_df.sort_values(by=['date', 'tic']).reset_index(drop=True)
    test_df.index = test_df.date.factorize()[0]

    # Env Setup
    stock_dimension = len(test_df.tic.unique())
    state_space = 1 + 2*stock_dimension + len(INDICATORS)*stock_dimension
    env_kwargs = {
        "hmax": 100, "initial_amount": 100000, 
        "num_stock_shares": [0] * stock_dimension,
        "buy_cost_pct": [0.001] * stock_dimension,
        "sell_cost_pct": [0.001] * stock_dimension,
        "state_space": state_space, "stock_dim": stock_dimension,
        "tech_indicator_list": INDICATORS, "action_space": stock_dimension,
        "reward_scaling": 1e-4
    }

    e_trade_gym = StockTradingEnv(df=test_df, **env_kwargs)
    
    print(f"📂 Loading model: {MODEL_PATH}")
    model = A2C.load(MODEL_PATH, device="cpu") 
    
    print("🚀 Running trading simulation...")
    df_account_value, df_actions = DRLAgent.DRL_prediction(
        model=model, 
        environment=e_trade_gym
    )
    
    # --- TIMEZONE FIX FOR FINRL STATS ---
    # Strip timezones to make the index "naive" to prevent TypeError
    df_account_value['date'] = pd.to_datetime(df_account_value['date'])
    df_account_value = df_account_value.set_index('date')
    if df_account_value.index.tz is not None:
        df_account_value.index = df_account_value.index.tz_localize(None)
    
    print("\n" + "="*40)
    print("📊 FINAL BACKTEST STATISTICS")
    print("="*40)
    
    try:
        perf_stats = backtest_stats(account_value=df_account_value)
        print(perf_stats)
    except Exception as e:
        print(f"⚠️ Stats library failed, but data is saved: {e}")
    
    # --- SAVE RESULTS ---
    df_actions.to_csv("trading_actions_2026.csv")
    df_account_value.to_csv("backtest_results_2026.csv")
    
    # --- PLOT ---
    plt.figure(figsize=(15, 8))
    plt.plot(df_account_value.index, df_account_value.account_value, label='AI Agent (A2C)', color='blue')
    plt.axhline(y=100000, color='red', linestyle='--', label='Initial Capital')
    plt.title(f"AI Trading Performance: {TEST_START} to {TEST_END}")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("backtest_performance_2026.png")
    
    print("\n✅ DONE!")
    print("📁 Files saved: 'trading_actions_2026.csv', 'backtest_performance_2026.png'")
    plt.show()

if __name__ == "__main__":
    run_backtest()