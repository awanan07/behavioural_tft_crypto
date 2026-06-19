import torch
import torch.nn as nn
import lightning.pytorch as pl
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from .loss import AsymmetricHuberLoss
import logging

logger = logging.getLogger(__name__)

def create_dataset(df: pd.DataFrame, config: dict):
    """
    Creates the TimeSeriesDataSet for PyTorch Forecasting.
    """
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
        time_varying_unknown_reals=[
            "open", "high", "low", "close", "volume",
            "rsi_14", "macd", "momentum_12", "atr_14", "bb_pos", 
            "hl_ratio", "co_ratio", "ema_slope_12", "sma_pos_20", 
            "adx_14", "price_slope_12", "vol_raw", "vol_ma_ratio", "price_vol_corr"
        ],
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    return dataset

def create_model(training_dataset: TimeSeriesDataSet, config: dict):
    """
    Initializes the TemporalFusionTransformer using frozen hyperparameters.
    """
    model_cfg = config['model']
    loss_cfg = config['loss']
    
    loss_fn = AsymmetricHuberLoss(
        delta=loss_cfg['delta'], 
        loss_aversion_lambda=loss_cfg['loss_aversion_lambda']
    )
    
    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=model_cfg['learning_rate'],
        hidden_size=model_cfg['hidden_size'],
        attention_head_size=model_cfg['attention_head_size'],
        dropout=model_cfg['dropout'],
        hidden_continuous_size=model_cfg['hidden_continuous_size'],
        loss=loss_fn,
        log_interval=10,
        reduce_on_plateau_patience=4,
    )
    return tft

class NativeLSTMBaseline(pl.LightningModule):
    """
    Model D: Native LSTM Baseline with standard PyTorch architecture.
    """
    def __init__(self, num_features: int, hidden_size: int = 64, layers: int = 2, dropout: float = 0.2087, lr: float = 0.0024):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0
        )
        self.regressor = nn.Linear(hidden_size, 1)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        encoder_cont = x['encoder_cont']
        lstm_out, _ = self.lstm(encoder_cont)
        last_hidden = lstm_out[:, -1, :]
        pred = self.regressor(last_hidden)
        return pred

    def training_step(self, batch, batch_idx):
        x, y = batch
        pred = self(x)
        target = y[0] if isinstance(y, tuple) else y
        loss = self.loss_fn(pred.squeeze(), target.squeeze())
        self.log('train_loss', loss, prog_bar=True, batch_size=x['encoder_cont'].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self(x)
        target = y[0] if isinstance(y, tuple) else y
        loss = self.loss_fn(pred.squeeze(), target.squeeze())
        self.log('val_loss', loss, prog_bar=True, batch_size=x['encoder_cont'].shape[0])
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        pred = self(x)
        return pred.squeeze()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


class PureLSTM(pl.LightningModule):
    """
    Model C: Pure LSTM (Custom Baseline variant).
    """
    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.2087, lr: float = 0.0024):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        encoder_cont = x["encoder_cont"]
        lstm_out, (hidden, cell) = self.lstm(encoder_cont)
        last_hidden = hidden[-1]
        out = self.dropout(last_hidden)
        pred = self.linear(out)
        return pred

    def training_step(self, batch, batch_idx):
        x, y = batch
        pred = self(x)
        target = y[0] if isinstance(y, tuple) else y
        loss = self.loss_fn(pred.squeeze(), target.squeeze())
        self.log('train_loss', loss, prog_bar=True, batch_size=x['encoder_cont'].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self(x)
        target = y[0] if isinstance(y, tuple) else y
        loss = self.loss_fn(pred.squeeze(), target.squeeze())
        self.log('val_loss', loss, prog_bar=True, batch_size=x['encoder_cont'].shape[0])
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        pred = self(x)
        return pred.squeeze()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
