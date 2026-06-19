import numpy as np
import pytest
from src.metrics import calculate_sortino_ratio, calculate_cvar

def test_calculate_sortino_ratio():
    # Symmetric returns
    returns_symmetric = np.array([0.01, -0.01, 0.02, -0.02])
    sortino = calculate_sortino_ratio(returns_symmetric)
    
    # Expected downside deviation: sqrt(mean([0.01^2, 0.02^2])) = sqrt((0.0001 + 0.0004)/2) = sqrt(0.00025) = 0.0158
    # Mean return = 0
    # Expected Sortino = 0
    assert sortino == 0.0
    
    # Positive returns only
    returns_positive = np.array([0.01, 0.02, 0.03])
    sortino_pos = calculate_sortino_ratio(returns_positive)
    assert sortino_pos == np.inf

def test_calculate_cvar():
    # 100 observations
    returns = np.linspace(-0.05, 0.05, 100)
    
    # 5% VaR is the 5th percentile
    # returns are linearly spaced, so bottom 5% are the first 5 elements
    expected_cvar = np.mean(returns[:5])
    
    cvar = calculate_cvar(returns, alpha=0.05)
    assert abs(cvar - expected_cvar) < 1e-5
