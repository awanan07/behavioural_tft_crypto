import os
import argparse
import pandas as pd
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet
from src.utils import lock_seeds, load_config, setup_logger
from src.model import create_dataset, create_model

def main():
    parser = argparse.ArgumentParser(description="Train Baseline Behavioral TFT")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--asset", type=str, default="BTCUSDT", help="Asset to train on")
    args = parser.parse_args()

    logger = setup_logger("train_baseline", "train_baseline.log")
    config = load_config(args.config)
    
    lock_seeds(42)
    logger.info(f"Locked seeds for deterministic training.")

    processed_file = os.path.join(config['data']['processed_dir'], f"{args.asset}_{config['data']['interval']}_engineered.parquet")
    if not os.path.exists(processed_file):
        logger.error(f"Data file not found: {processed_file}. Run data pipeline first.")
        return

    logger.info(f"Loading data for {args.asset}...")
    df = pd.read_parquet(processed_file)
    
    # Train / Val / Test Split
    # Since this is a baseline, we'll use a simple 80-10-10 split for demonstration
    # Real cross-validation logic should be handled in a loop
    val_cutoff = int(len(df) * 0.8)
    test_cutoff = int(len(df) * 0.9)
    
    train_df = df.iloc[:val_cutoff]
    val_df = df.iloc[val_cutoff:test_cutoff]
    
    logger.info("Initializing TimeSeriesDataSet...")
    train_dataset = create_dataset(train_df, config)
    val_dataset = TimeSeriesDataSet.from_dataset(train_dataset, val_df, predict=True, stop_randomization=True)
    
    train_dataloader = train_dataset.to_dataloader(train=True, batch_size=config['training']['batch_size'], num_workers=0)
    val_dataloader = val_dataset.to_dataloader(train=False, batch_size=config['training']['batch_size'], num_workers=0)
    
    logger.info("Initializing Behavioral Temporal Fusion Transformer...")
    tft = create_model(train_dataset, config)
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-4,
        patience=config['training']['patience'],
        verbose=False,
        mode="min"
    )
    
    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        accelerator="auto",
        gradient_clip_val=config['training']['gradient_clip_val'],
        callbacks=[early_stop_callback],
        enable_checkpointing=True,
        default_root_dir="models/"
    )
    
    logger.info("Starting training loop...")
    trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    
    logger.info("Training complete. Best model saved in models/")

if __name__ == "__main__":
    main()
