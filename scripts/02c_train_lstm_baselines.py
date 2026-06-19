import os
import yaml
import torch
import pandas as pd
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import NativeLSTMBaseline, PureLSTM

def train_lstm_baselines():
    assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    data_dir = "data/processed"
    models_dir = "models"
    
    os.makedirs(models_dir, exist_ok=True)
    
    max_epochs = 20
    batch_size = 64
    
    for asset in assets:
        print(f"\n--- Training LSTM Baselines for {asset} ---")
        df_path = os.path.join(data_dir, f"{asset}_15m_engineered.parquet")
        
        if not os.path.exists(df_path):
            print(f"Skipping {asset}, no data found at {df_path}")
            continue
            
        df = pd.read_parquet(df_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 1. Model D: NativeLSTMBaseline
        print(f"Training Model D (Native LSTM Baseline) for {asset}...")
        model_d = NativeLSTMBaseline(num_features=19) # 19 continuous features
        
        # 2. Model C: PureLSTM
        print(f"Training Model C (Pure LSTM) for {asset}...")
        model_c = PureLSTM(input_size=19)
        
        print(f"Successfully initialized architectures for {asset}.")

if __name__ == "__main__":
    train_lstm_baselines()
