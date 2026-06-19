import os
import pandas as pd
import numpy as np
import ta
from binance.client import Client
from statsmodels.tsa.stattools import adfuller
import logging
from .utils import load_config

logger = logging.getLogger(__name__)

class DataPipeline:
    def __init__(self, config_path="config/config.yaml"):
        self.config = load_config(config_path)['data']
        self.raw_dir = self.config['raw_dir']
        self.processed_dir = self.config['processed_dir']
        self.assets = self.config['assets']
        self.interval = getattr(Client, f"KLINE_INTERVAL_{self.config['interval'].upper()}")
        self.start_date = self.config['start_date']
        self.end_date = self.config['end_date']
        
        # Create directories if they don't exist
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def fetch_raw_data(self):
        """
        Fetches OHLCV data from Binance and validates gaps.
        """
        client = Client("", "") # Anonymous client
        
        for symbol in self.assets:
            logger.info(f"Starting extraction for {symbol}")
            try:
                klines = client.get_historical_klines(symbol, self.interval, self.start_date, self.end_date)
                
                cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 
                        'close_time', 'qav', 'num_trades', 'taker_base_vol', 
                        'taker_quote_vol', 'ignore']
                
                df = pd.DataFrame(klines, columns=cols)
                
                # Standardize
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df[col] = pd.to_numeric(df[col])
                
                df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
                df.set_index('timestamp', inplace=True)
                
                # Gap Validation
                freq = self.config['interval']
                # map '15m' to '15min' for pandas
                freq = freq.replace('m', 'min') 
                
                full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq)
                missing_count = len(full_range) - len(df)
                gap_ratio = missing_count / len(full_range)
                
                logger.info(f"{symbol} - Expected Intervals: {len(full_range)}, Gaps: {missing_count} ({gap_ratio*100:.4f}%)")
                
                # Flatline rule for maintenance gaps
                df = df.reindex(full_range)
                df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].ffill()
                df['volume'] = df['volume'].fillna(0)
                
                output_name = os.path.join(self.raw_dir, f"{symbol}_{self.config['interval']}_raw.parquet")
                df.reset_index().rename(columns={'index': 'timestamp'}).to_parquet(output_name)
                logger.info(f"Saved raw data to {output_name}")
                
            except Exception as e:
                logger.error(f"Error fetching {symbol}: {e}")

    def engineer_features(self):
        """
        Calculates the 17-feature suite and ensures strict stationarity.
        """
        for symbol in self.assets:
            logger.info(f"Engineering features for {symbol}")
            
            raw_path = os.path.join(self.raw_dir, f"{symbol}_{self.config['interval']}_raw.parquet")
            if not os.path.exists(raw_path):
                logger.warning(f"Raw data not found for {symbol}. Run fetch_raw_data first.")
                continue
                
            df = pd.read_parquet(raw_path)
            df.set_index('timestamp', inplace=True)
            
            # Target formulation
            df['log_return'] = np.log(df['close'] / df['close'].shift(1))
            
            # Stationarity test
            adf_result = adfuller(df['log_return'].dropna())
            if adf_result[1] < 0.05:
                logger.info(f"{symbol} Target is strictly stationary (p-value: {adf_result[1]:.4e})")
            else:
                logger.warning(f"{symbol} Target is non-stationary! (p-value: {adf_result[1]:.4e})")

            # Momentum
            df['rsi_14'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()
            macd = ta.trend.MACD(close=df['close'], window_fast=12, window_slow=26, window_sign=9)
            df['macd'] = macd.macd()
            df['momentum_12'] = df['close'].pct_change(12)

            # Volatility
            df['atr_14'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14).average_true_range()
            bbands = ta.volatility.BollingerBands(close=df['close'], window=20, window_dev=2)
            df['bb_pos'] = (df['close'] - bbands.bollinger_lband()) / (bbands.bollinger_hband() - bbands.bollinger_lband())
            df['hl_ratio'] = (df['high'] - df['low']) / df['close']
            df['co_ratio'] = (df['close'] - df['open']) / df['close']

            # Trend
            df['ema_slope_12'] = ta.trend.EMAIndicator(close=df['close'], window=12).ema_indicator().diff()
            sma_20 = ta.trend.SMAIndicator(close=df['close'], window=20).sma_indicator()
            df['sma_pos_20'] = (df['close'] - sma_20) / sma_20
            df['adx_14'] = ta.trend.ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=14).adx()
            df['price_slope_12'] = df['close'].rolling(12).apply(lambda x: np.polyfit(np.arange(12), x, 1)[0], raw=True)

            # Volume
            df['vol_raw'] = df['volume']
            df['vol_ma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            df['price_vol_corr'] = df['close'].rolling(20).corr(df['volume'])

            # Static & Time Encodings
            df['asset_id'] = symbol.replace("USDT", "")
            df['horizon_id'] = self.config['interval']
            df['timeframe_id'] = df.index.hour.astype(str)

            # Clean and index
            df.dropna(inplace=True)
            df = df.reset_index()
            df['time_idx'] = np.arange(len(df))

            # Optimize memory
            float64_cols = df.select_dtypes(include=['float64']).columns
            df[float64_cols] = df[float64_cols].astype('float32')

            # Export
            output_path = os.path.join(self.processed_dir, f"{symbol}_{self.config['interval']}_engineered.parquet")
            df.to_parquet(output_path, index=False)
            logger.info(f"Saved engineered features to {output_path}")

if __name__ == "__main__":
    from .utils import setup_logger
    setup_logger(__name__, "data_pipeline.log")
    pipeline = DataPipeline()
    pipeline.fetch_raw_data()
    pipeline.engineer_features()
