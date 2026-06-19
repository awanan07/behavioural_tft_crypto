import os
import argparse
import pandas as pd
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet
from src.utils import lock_seeds, load_config, setup_logger
from src.model import create_dataset, create_model

def main():
    parser = argparse.ArgumentParser(description="Lambda Sensitivity Sweep")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--asset", type=str, default="BTCUSDT")
    args = parser.parse_args()

    logger = setup_logger("lambda_sweep", "lambda_sweep.log")
    config = load_config(args.config)
    lock_seeds(42)
    
    lambdas = config['experiments']['lambda_sweep']
    processed_file = os.path.join(config['data']['processed_dir'], f"{args.asset}_{config['data']['interval']}_engineered.parquet")
    
    if not os.path.exists(processed_file):
        logger.error("Run data pipeline first.")
        return
        
    df = pd.read_parquet(processed_file)
    val_cutoff = int(len(df) * 0.8)
    test_cutoff = int(len(df) * 0.9)
    train_df = df.iloc[:val_cutoff]
    val_df = df.iloc[val_cutoff:test_cutoff]

    train_dataset = create_dataset(train_df, config)
    val_dataset = TimeSeriesDataSet.from_dataset(train_dataset, val_df, predict=True, stop_randomization=True)
    
    train_dl = train_dataset.to_dataloader(train=True, batch_size=config['training']['batch_size'], num_workers=0)
    val_dl = val_dataset.to_dataloader(train=False, batch_size=config['training']['batch_size'], num_workers=0)

    for loss_aversion in lambdas:
        logger.info(f"--- Training Behavioral TFT with Lambda = {loss_aversion} ---")
        
        # Override config lambda
        config['loss']['loss_aversion_lambda'] = loss_aversion
        tft = create_model(train_dataset, config)
        
        early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=config['training']['patience'], mode="min")
        
        trainer = pl.Trainer(
            max_epochs=config['training']['max_epochs'],
            accelerator="auto",
            gradient_clip_val=config['training']['gradient_clip_val'],
            callbacks=[early_stop],
            enable_checkpointing=True,
            default_root_dir=f"models/lambda_sweep_{str(loss_aversion).replace('.', '_')}/"
        )
        
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
        logger.info(f"Finished Lambda {loss_aversion}. Checkpoint saved.")

if __name__ == "__main__":
    main()
