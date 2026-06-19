import argparse
from src.data import DataPipeline
from src.utils import setup_logger

def main():
    parser = argparse.ArgumentParser(description="Download and process cryptocurrency data from Binance")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    args = parser.parse_args()

    logger = setup_logger("data_pipeline", "data_pipeline.log")
    logger.info("Starting Data Pipeline...")

    pipeline = DataPipeline(config_path=args.config)
    
    logger.info("Step 1/2: Fetching raw data from Binance")
    pipeline.fetch_raw_data()
    
    logger.info("Step 2/2: Engineering features and ensuring stationarity")
    pipeline.engineer_features()
    
    logger.info("Data Pipeline Complete.")

if __name__ == "__main__":
    main()
