# Optimizing Risk-Adjusted Cryptocurrency Forecasting with Prospect Theory and Temporal Fusion Transformer

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai/)

This repository contains the official codebase for the paper on **"Optimizing Risk-Adjusted Cryptocurrency Forecasting with Prospect Theory and Temporal Fusion Transformer"**. 

We introduce a novel **Asymmetric Huber Loss** function integrated into a **Temporal Fusion Transformer (TFT)**. By leveraging Kahneman and Tversky's **Prospect Theory**, our model explicitly accounts for investor loss aversion, strictly penalizing downside prediction errors (which lead to financial losses) while treating upside errors neutrally.

## ? Repository Structure

```text
├── config/                  # Hyperparameter configurations (YAML)
├── data/                    # Raw and processed datasets (ignored in git)
├── models/                  # Pre-trained checkpoints (ignored in git)
├── assets/                  # Figures and performance summary tables
├── src/                     # Core Deep Learning modules
│   ├── data.py              # Binance API & Strict Feature Engineering
│   ├── loss.py              # Asymmetric Huber Loss (Prospect Theory)
│   ├── model.py             # Temporal Fusion Transformer wrapper
│   └── metrics.py           # Financial evaluation (Sortino, CVaR)
├── scripts/                 # Reproducibility scripts for all experiments
├── tests/                   # Pytest suite for mathematical soundness
└── notebooks/               # Demonstration notebooks
```

## ? Installation & Reproducibility

> [!IMPORTANT]
> **Data & Checkpoint Notice:** Due to GitHub's file size constraints (LFS limits), the raw Binance parquet files, inference CSV predictions, and the PyTorch `.ckpt` model checkpoints are **not** included in this repository. To reproduce the master tables and equity curves, you must execute the pipeline from Phase 1 to automatically fetch the data and train the models locally.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/username/behavioral-tft-crypto.git
cd behavioral-tft-crypto

# 2. Install dependencies and the `src` package locally
pip install -e .
```

### Methodology Flowchart & Experimental Design

The repository strictly implements the 5-phase methodology from our study:

#### Phase 1: Multi-Asset Data Pipeline
*   **Data Extraction:** High-frequency 15-minute OHLCV data extracted via the Binance API spanning 2022 to 2025.
*   **Target Assets:** Bitcoin (BTC), Ethereum (ETH), and Solana (SOL).
*   **Data Cleaning:** Strict flatline missing data handling to preserve temporal integrity.

#### Phase 2: Preprocessing and Engineering
*   **Feature Creation:** 17 dynamic technical variables categorized into Momentum, Volatility, Trend, and Volume.
*   **Transformation:** Log-returns are applied directly (`target_normalize=None`) to preserve raw market variance. All features are rigorously tested for stationarity using the Augmented Dickey-Fuller (ADF) test.
*   **Sequence Generation:** A 512-step lookback window predicting a 1-step forecast horizon.

#### Phase 3: Core Deep Learning Architecture
*   **Base Model:** Temporal Fusion Transformer (TFT).
*   **The Innovation:** The **Asymmetric Huber Loss Function**. Integrating Behavioral Logic via Prospect Theory, utilizing a loss aversion coefficient ($\lambda = 2.25$) to explicitly penalize false optimism.
*   **Interpretability:** Variable Selection Networks (VSN) and Gated Residual Networks (GRN) natively provide feature-level attention mapping.

#### Phase 4: Training & Model Taxonomy
Training utilizes Annual Expanding Window Cross-Validation testing across two distinct temporal folds (2024 and 2025 Out-of-Sample). Hyperparameters are optimized via Global Bayesian Optimization (Optuna).

We benchmark the proposed architecture against 5 baselines:
*   **Model A (Behavioral TFT):** Proposed model integrating Asymmetric Huber Loss (Prospect Theory $\lambda = 2.25$).
*   **Model B (Standard TFT):** Baseline Transformer utilizing standard symmetric Huber loss.
*   **Model C (TFT + MSE):** Transformer benchmark utilizing standard Mean Squared Error.
*   **Model D (LSTM + MSE):** Recurrent neural network benchmark.
*   **Model E (AR-GARCH):** Traditional econometric benchmark (AR(1)-GARCH(1,1) with Student's t-distribution).
*   **Model F (Buy & Hold):** Passive market baseline.
*   **Lambda Sensitivity:** An empirical sweep evaluating coefficient values from $\lambda = 1.0$ to $3.0$.

#### Phase 5: Rigorous Statistical Evaluation
*   **Market Realism:** Transaction Cost Sensitivity Analysis simulating continuous equity under $0.10\%$, $0.15\%$, and $0.20\%$ friction tiers.
*   **Financial Metrics:** Sortino Ratio and Maximum Drawdown measure true capital preservation.
*   **Predictive Accuracy:** Diebold-Mariano Test for statistical significance of predictions.
*   **Financial Utility Proof:** Wilcoxon Signed-Rank Test.

### Reproducing the Experiments

The pipeline is completely deterministic (`src/utils.lock_seeds(42)`). Execute the scripts sequentially to perfectly replicate the study:

```bash
# Phase 1 & 2: Download Binance data and compute 17 strictly stationary technical features
python scripts/01_download_and_process_data.py

# Phase 3 & 4: Core Deep Learning Training & Optuna Global Bayesian Optimization
python scripts/02b_run_optuna_sweep.py          # Finds optimal hyperparameters
python scripts/02_train_baseline.py --asset BTCUSDT  # Trains Model A, B, C
python scripts/02c_train_lstm_baselines.py      # Trains Model D

# Phase 4 (Continued): Ablation and Lambda Sensitivity
python scripts/03_run_ablation_studies.py
python scripts/04_run_lambda_sweep.py

# Phase 5: Rigorous Statistical Evaluation (Multi-Asset Forward Folds)
python scripts/05_evaluate_oos.py               # Generates DL predictions (Models A-D)
python scripts/05b_evaluate_baselines.py        # Generates baseline predictions (Models E-F)

# Phase 6: Financial Continuous Simulation & Statistical Proof
# Generates equity curves under friction tiers (0.10%, 0.15%, 0.20%) and tests (DM, Wilcoxon)
python scripts/06_evaluate_simulation_and_stats.py

# Phase 7: Interpretability & Visualization
# Extracts VSN Attention Maps and renders publication-ready plots
python scripts/07_generate_figures.py
```

## ? Mathematical Validation

To prove the mathematical correctness of our custom Asymmetric Huber Loss function, we provide a pytest suite:

```bash
pytest tests/
```

## ? Citation

If you use this code or the Asymmetric Huber Loss in your research, please cite our paper:

```bibtex
@article{rahman2026optimizing,
  title={Optimizing Risk-Adjusted Cryptocurrency Forecasting with Prospect Theory and Temporal Fusion Transformer},
  author={Abdul Rahman, Abdul Aidil Azrie},
  journal={TBD},
  year={2026}
}
```
