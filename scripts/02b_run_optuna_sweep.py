import os
import argparse
import pandas as pd
import optuna
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from optuna.integration import PyTorchLightningPruningCallback
from pytorch_forecasting import TimeSeriesDataSet
from src.utils import lock_seeds, load_config, setup_logger
from src.model import create_dataset, create_model

def objective(trial, train_dataset, val_dataset, config):
    # Hyperparameters to tune
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128])
    attention_head_size = trial.suggest_categorical("attention_head_size", [1, 4])
    dropout = trial.suggest_float("dropout", 0.1, 0.3)
    hidden_continuous_size = trial.suggest_categorical("hidden_continuous_size", [8, 16])
    
    # Update config dynamically for this trial
    config['model']['learning_rate'] = lr
    config['model']['hidden_size'] = hidden_size
    config['model']['attention_head_size'] = attention_head_size
    config['model']['dropout'] = dropout
    config['model']['hidden_continuous_size'] = hidden_continuous_size
    
    train_dl = train_dataset.to_dataloader(train=True, batch_size=config['training']['batch_size'], num_workers=0)
    val_dl = val_dataset.to_dataloader(train=False, batch_size=config['training']['batch_size'], num_workers=0)
    
    tft = create_model(train_dataset, config)
    
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=3, mode="min")
    pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")
    
    trainer = pl.Trainer(
        max_epochs=10, # Limit epochs during optuna sweep for speed
        accelerator="auto",
        enable_checkpointing=False,
        callbacks=[early_stop_callback, pruning_callback],
        logger=False
    )
    
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    return trainer.callback_metrics["val_loss"].item()

def main():
    parser = argparse.ArgumentParser(description="Run Optuna Hyperparameter Sweep")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    logger = setup_logger("optuna_sweep", "optuna_sweep.log")
    config = load_config(args.config)
    lock_seeds(42)
    
    logger.info("Starting Optuna Hyperparameter Optimization...")
    
    processed_file = os.path.join(config['data']['processed_dir'], f"BTCUSDT_{config['data']['interval']}_engineered.parquet")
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
    
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, train_dataset, val_dataset, config), n_trials=20)
    
    logger.info(f"Number of finished trials: {len(study.trials)}")
    logger.info("Best trial:")
    trial = study.best_trial
    logger.info(f"  Value: {trial.value}")
    logger.info("  Params: ")
    for key, value in trial.params.items():
        logger.info(f"    {key}: {value}")

if __name__ == "__main__":
    main()
