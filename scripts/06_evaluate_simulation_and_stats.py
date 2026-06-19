import os
import argparse
import pandas as pd
import numpy as np
from src.utils import load_config, setup_logger
from src.metrics import evaluate_model_financials, simulate_equity_curve
from src.statistics import dm_test, wilcoxon_test

def main():
    parser = argparse.ArgumentParser(description="Evaluate Vectorized Simulation and Statistical Significance")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    logger = setup_logger("evaluate_simulation", "evaluate_simulation.log")
    config = load_config(args.config)
    
    logger.info("Starting Phase 6 and Phase 7 Logic: Equity Simulation and Econometrics.")
    
    oos_assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    models = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE", "ModelF"]
    fee_tiers = [0.001, 0.0015, 0.002]
    
    master_df_list = []
    metrics_records = []
    
    # --- PHASE 6: EQUITY SIMULATION ---
    for asset in oos_assets:
        for model in models:
            pred_file = os.path.join(config['data']['processed_dir'], f"{model}_{asset}_Full_OOS_Preds.csv")
            
            if not os.path.exists(pred_file):
                logger.warning(f"Predictions missing for {model} {asset}. Run preceding scripts.")
                continue
                
            df = pd.read_csv(pred_file)
            actual_ret = df['actual_log_return'].values
            pred_ret = df['predicted_log_return'].values
            
            # Simulate across fee tiers
            for fee in fee_tiers:
                eq_curve, signals, trades = simulate_equity_curve(actual_ret, pred_ret, fee_tier=fee)
                df[f'Equity_Curve_{fee}'] = eq_curve
                
                # Phase 7: Financial Metrics
                metrics = evaluate_model_financials(actual_ret, pred_ret, fee_tier=fee)
                metrics.update({
                    "Asset": asset,
                    "Model": model,
                    "Fee_Tier": fee,
                    "Total_Trades": np.sum(trades)
                })
                metrics_records.append(metrics)
            
            df['Asset'] = asset
            df['Model'] = model
            master_df_list.append(df)
            
    if not master_df_list:
        logger.error("No prediction files found. Exiting.")
        return
        
    master_df = pd.concat(master_df_list, ignore_index=True)
    master_csv = os.path.join(config['data']['processed_dir'], "Equity_Curves_Master.csv")
    master_df.to_csv(master_csv, index=False)
    logger.info(f"Saved {len(master_df)} rows to {master_csv}")
    
    metrics_df = pd.DataFrame(metrics_records)
    metrics_csv = os.path.join(config['data']['processed_dir'], "Table_4_1_Master_Results.csv")
    metrics_df.to_csv(metrics_csv, index=False)
    logger.info(f"Saved Financial Metrics to {metrics_csv}")
    
    # --- PHASE 7: STATISTICAL TESTS ---
    logger.info("Running Diebold-Mariano and Wilcoxon Tests against Model A (Behavioral TFT)...")
    stats_records = []
    
    for asset in oos_assets:
        asset_df = master_df[master_df['Asset'] == asset]
        model_a_df = asset_df[asset_df['Model'] == 'ModelA']
        
        if model_a_df.empty: continue
        y_true = model_a_df['actual_log_return'].values
        pred_a = model_a_df['predicted_log_return'].values
        eq_a = model_a_df['Equity_Curve_0.001'].values
        
        for model in [m for m in models if m != "ModelA"]:
            comp_df = asset_df[asset_df['Model'] == model]
            if comp_df.empty: continue
            
            pred_b = comp_df['predicted_log_return'].values
            eq_b = comp_df['Equity_Curve_0.001'].values
            
            # DM Test (Model F is passive, skip DM for it)
            if model != 'ModelF':
                dm_stat, dm_p = dm_test(y_true, pred_a, pred_b)
            else:
                dm_stat, dm_p = np.nan, np.nan
                
            w_stat, w_p = wilcoxon_test(eq_a, eq_b)
            
            stats_records.append({
                "Asset": asset,
                "Comparison": f"Model A vs {model}",
                "DM_Stat": dm_stat,
                "DM_p_value": dm_p,
                "Wilcoxon_Stat": w_stat,
                "Wilcoxon_p_value": w_p
            })
            
    if stats_records:
        stats_df = pd.DataFrame(stats_records)
        stats_csv = os.path.join(config['data']['processed_dir'], "Table_4_2_Statistical_Tests.csv")
        stats_df.to_csv(stats_csv, index=False)
        logger.info(f"Saved Econometric Tests to {stats_csv}")

if __name__ == "__main__":
    main()
