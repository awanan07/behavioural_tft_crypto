import os
import argparse
import pandas as pd
import numpy as np
import warnings
from arch import arch_model
from src.utils import load_config, setup_logger

warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser(description="Evaluate Baseline Models (Model E: AR-GARCH & Model F: Buy & Hold)")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    logger = setup_logger("evaluate_baselines", "evaluate_baselines.log")
    config = load_config(args.config)
    
    oos_assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    
    folds = [
        {
            "name": "Fold 1", "tag": "Fold 1 (2024 Test)",
            "train_end": "2023-09-30 23:59:59", "test_start": "2024-01-01 00:00:00", "test_end": "2024-12-31 23:59:59"
        },
        {
            "name": "Fold 2", "tag": "Fold 2 (2025 Test)",
            "train_end": "2024-09-30 23:59:59", "test_start": "2025-01-01 00:00:00", "test_end": "2025-12-31 23:59:59"
        }
    ]
    
    logger.info("Generating Model E (AR-GARCH) and Model F (Buy & Hold) Predictions...")
    
    for asset in oos_assets:
        processed_file = os.path.join(config['data']['processed_dir'], f"{asset}_{config['data']['interval']}_engineered.parquet")
        
        if not os.path.exists(processed_file):
            logger.warning(f"Data for {asset} missing. Skipping.")
            continue
            
        df = pd.read_parquet(processed_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        csv_path_e = os.path.join(config['data']['processed_dir'], f"ModelE_{asset}_Full_OOS_Preds.csv")
        csv_path_f = os.path.join(config['data']['processed_dir'], f"ModelF_{asset}_Full_OOS_Preds.csv")
        
        if os.path.exists(csv_path_e): os.remove(csv_path_e)
        if os.path.exists(csv_path_f): os.remove(csv_path_f)
        
        for f in folds:
            logger.info(f"Processing {asset} - {f['name']}")
            
            train_mask = df['timestamp'] <= pd.to_datetime(f['train_end'])
            train_df = df[train_mask].copy()
            
            test_mask = (df['timestamp'] >= pd.to_datetime(f['test_start'])) & (df['timestamp'] <= pd.to_datetime(f['test_end']))
            test_df = df[test_mask].copy()
            
            # --- MODEL F: Buy & Hold ---
            # Always predict a small positive return to force Long position
            model_f_preds = np.full(len(test_df), 1e-5)
            
            res_df_f = pd.DataFrame({
                "timestamp": test_df["timestamp"].values,
                "actual_log_return": test_df["log_return"].values,
                "predicted_log_return": model_f_preds,
                "model": "Model F (Buy & Hold)",
                "fold": f['tag']
            })
            
            mode_f = 'a' if os.path.exists(csv_path_f) else 'w'
            res_df_f.to_csv(csv_path_f, mode=mode_f, header=not os.path.exists(csv_path_f), index=False)
            
            # --- MODEL E: AR-GARCH ---
            SCALE = 10.0
            train_returns = train_df['log_return'].values * SCALE
            test_returns = test_df['log_return'].values * SCALE
            full_returns = np.concatenate([train_returns, test_returns])
            train_length = len(train_returns)
            
            try:
                am_full = arch_model(full_returns, mean='AR', lags=1, vol='Garch', p=1, q=1, dist='t', rescale=False)
                fitted_res = am_full.fit(last_obs=train_length, update_freq=0, disp='off')
                
                forecasts = fitted_res.forecast(start=train_length - 1, align='target', reindex=True)
                pred_series = forecasts.mean['h.1'].iloc[train_length:].values
                
                predicted_log_return = pred_series.flatten() / SCALE
                
                res_df_e = pd.DataFrame({
                    "timestamp": test_df["timestamp"].values,
                    "actual_log_return": test_df["log_return"].values,
                    "predicted_log_return": predicted_log_return,
                    "model": "Model E (AR-GARCH)",
                    "fold": f['tag']
                })
                
                res_df_e = res_df_e.dropna()
                
                mode_e = 'a' if os.path.exists(csv_path_e) else 'w'
                res_df_e.to_csv(csv_path_e, mode=mode_e, header=not os.path.exists(csv_path_e), index=False)
                logger.info(f"AR-GARCH successfully fit and evaluated for {asset} - {f['name']}")
                
            except Exception as e:
                logger.error(f"Failed to fit AR-GARCH for {asset} {f['name']}: {e}")

    logger.info("Baseline evaluations complete.")

if __name__ == "__main__":
    main()
