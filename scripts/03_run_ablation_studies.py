import os
import argparse
import pandas as pd
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet
from src.utils import lock_seeds, load_config, setup_logger
from src.model import create_model

def create_ablation_dataset(df: pd.DataFrame, config: dict, features: list):
    max_encoder_length = config['model']['max_encoder_length']
    max_prediction_length = config['model']['max_prediction_length']
    
    dataset = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="log_return",
        group_ids=["asset_id"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["asset_id"],
        time_varying_known_categoricals=["horizon_id", "timeframe_id"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["open", "high", "low", "close", "volume"] + features,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    return dataset

def main():
    parser = argparse.ArgumentParser(description="Feature Ablation Studies")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--asset", type=str, default="BTCUSDT")
    args = parser.parse_args()

    logger = setup_logger("ablation", "ablation_studies.log")
    config = load_config(args.config)
    lock_seeds(42)
    
    processed_file = os.path.join(config['data']['processed_dir'], f"{args.asset}_{config['data']['interval']}_engineered.parquet")
    if not os.path.exists(processed_file):
        logger.error("Run data pipeline first.")
        return
        
    df = pd.read_parquet(processed_file)
    val_cutoff = int(len(df) * 0.8)
    test_cutoff = int(len(df) * 0.9)
    train_df = df.iloc[:val_cutoff]
    val_df = df.iloc[val_cutoff:test_cutoff]

    feature_groups = {
        "All_Features": ["rsi_14", "macd", "momentum_12", "atr_14", "bb_pos", "hl_ratio", "co_ratio", "ema_slope_12", "sma_pos_20", "adx_14", "price_slope_12", "vol_raw", "vol_ma_ratio", "price_vol_corr"],
        "Technical_Only": ["rsi_14", "macd", "momentum_12", "atr_14", "bb_pos", "hl_ratio", "co_ratio", "ema_slope_12", "sma_pos_20", "adx_14", "price_slope_12"],
        "Volume_Only": ["vol_raw", "vol_ma_ratio", "price_vol_corr"],
        "Price_Only": []
    }
    
    for group_name, features in feature_groups.items():
        logger.info(f"--- Training Ablation: {group_name} ---")
        
        train_dataset = create_ablation_dataset(train_df, config, features)
        val_dataset = TimeSeriesDataSet.from_dataset(train_dataset, val_df, predict=True, stop_randomization=True)
        
        train_dl = train_dataset.to_dataloader(train=True, batch_size=config['training']['batch_size'], num_workers=0)
        val_dl = val_dataset.to_dataloader(train=False, batch_size=config['training']['batch_size'], num_workers=0)
        
        tft = create_model(train_dataset, config)
        
        early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=config['training']['patience'], mode="min")
        
        trainer = pl.Trainer(
            max_epochs=config['training']['max_epochs'],
            accelerator="auto",
            gradient_clip_val=config['training']['gradient_clip_val'],
            callbacks=[early_stop],
            enable_checkpointing=True,
            default_root_dir=f"models/ablation_{group_name}/"
        )
        
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
        logger.info(f"Finished {group_name}. Checkpoint saved.")

if __name__ == "__main__":
    main()
