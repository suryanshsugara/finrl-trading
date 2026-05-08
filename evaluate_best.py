import os
from stable_baselines3 import PPO
from train_ppo_phase2 import setup_device, load_data, downsample_data, clean_data, add_indicators, optimize_memory, create_vec_envs, evaluate_model

def main():
    device = setup_device()
    df = optimize_memory(add_indicators(clean_data(downsample_data(load_data(), '15min'))))
    df = df.sort_values(['date', 'tic']).reset_index(drop=True)
    df.index = df['date'].factorize()[0]

    env, env_kwargs = create_vec_envs(df)
    model = PPO.load("trained_models_phase2/PPO_phase2_config_A_cons_s100.zip", env=env, device=device)
    res = evaluate_model(model, df, env_kwargs, "final_eval", save_plot=True)
    print(f"\n>>>> FINAL METRICS: Return={res['return_pct']}%, Sharpe={res['sharpe']}, MaxDD={res['max_dd_pct']}%, Trades={res['trades']} <<<<\n")

if __name__ == '__main__':
    main()
