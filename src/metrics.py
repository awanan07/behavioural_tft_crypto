import numpy as np
import pandas as pd

ANNUAL_FACTOR = 35040
SQRT_ANNUAL_FACTOR = np.sqrt(ANNUAL_FACTOR)

def calc_annualized_return(equity_series: pd.Series) -> float:
    if len(equity_series) == 0: return 0.0
    total_return = equity_series.iloc[-1] / equity_series.iloc[0]
    years = len(equity_series) / ANNUAL_FACTOR
    return float((total_return ** (1 / years)) - 1)

def calc_annualized_sharpe(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    if len(returns) == 0 or np.std(returns) == 0: return 0.0
    mean_return = np.mean(returns) - (risk_free_rate / ANNUAL_FACTOR)
    return float((mean_return / np.std(returns)) * SQRT_ANNUAL_FACTOR)

def calc_max_drawdown(equity_series: pd.Series) -> float:
    if len(equity_series) == 0: return 0.0
    peak = equity_series.cummax()
    drawdown = (equity_series - peak) / peak
    return float(drawdown.min())

def calc_theils_u2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    numerator = np.sum((y_pred - y_true)**2)
    denominator = np.sum(y_true**2)
    if denominator == 0: return 0.0
    return float(np.sqrt(numerator / denominator))

def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """
    Calculates the annualized Sortino Ratio for 15-minute interval data.
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return np.inf
        
    downside_deviation = np.sqrt(np.mean(downside_returns**2))
    if downside_deviation == 0:
        return np.inf
        
    # Annualize (4 intervals/hour * 24 hours * 365 days = 35040)
    annualization_factor = 35040
    mean_return = np.mean(excess_returns) * annualization_factor
    annualized_downside_dev = downside_deviation * np.sqrt(annualization_factor)
    
    return float(mean_return / annualized_downside_dev)

def calculate_cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
    """
    Calculates the Conditional Value at Risk (CVaR) at the given alpha level (default 95% confidence).
    """
    if len(returns) == 0:
        return 0.0
        
    var = np.percentile(returns, alpha * 100)
    cvar = returns[returns <= var].mean()
    
    return float(cvar)

def simulate_equity_curve(actual_log_returns: np.ndarray, predicted_log_returns: np.ndarray, fee_tier: float = 0.001):
    """
    Simulates the vectorised compounding equity curve including transaction friction.
    (Phase 6 Logic)
    """
    # S_t: If prediction > 0, go Long (1.0). Otherwise, hold Cash (0.0)
    signals = np.where(predicted_log_returns > 0, 1.0, 0.0)
    
    # S_{t-1}: Shift the signal to reflect market reality (holding previous signal into current candle)
    signals_previous = np.roll(signals, shift=1)
    signals_previous[0] = 0.0
    
    # Trades = |S_t - S_{t-1}|
    trades = np.abs(signals - signals_previous)
    
    # Convert log returns back to simple returns for equity math
    actual_simple_returns = np.exp(actual_log_returns) - 1
    
    # Equity_t = Equity_{t-1} * (1 + S_{t-1} * R_t) * (1 - c * Trades)
    step_multiplier = (1 + signals_previous * actual_simple_returns) * (1 - fee_tier * trades)
    
    # Compound the multipliers
    equity_curve = np.cumprod(step_multiplier)
    
    return equity_curve, signals, trades

def evaluate_model_financials(actual_log_returns: np.ndarray, predicted_log_returns: np.ndarray, fee_tier: float = 0.001):
    """
    Evaluates the Sortino and CVaR using the simulated equity curve.
    """
    equity_curve, _, _ = simulate_equity_curve(actual_log_returns, predicted_log_returns, fee_tier)
    
    # Re-calculate simple strategy returns from the equity curve
    # Eq_t / Eq_{t-1} - 1
    strategy_returns = np.diff(equity_curve, prepend=1.0) / np.roll(equity_curve, shift=1)
    strategy_returns[0] = equity_curve[0] - 1.0
    
    sortino = calculate_sortino_ratio(strategy_returns)
    cvar = calculate_cvar(strategy_returns)
    
    # Need to pass as pandas series for return and drawdown
    equity_series = pd.Series(equity_curve)
    ann_return = calc_annualized_return(equity_series)
    ann_sharpe = calc_annualized_sharpe(strategy_returns)
    max_dd = calc_max_drawdown(equity_series)
    
    return {
        "Annualized_Return": ann_return,
        "Annualized_Sharpe": ann_sharpe,
        "Sortino_Ratio": sortino,
        "Max_Drawdown": max_dd,
        "CVaR_95": cvar,
        "Final_Equity": float(equity_curve[-1])
    }
