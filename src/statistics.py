import numpy as np
import scipy.stats as stats
from scipy.stats import wilcoxon

def dm_test(actual: np.ndarray, pred1: np.ndarray, pred2: np.ndarray, h: int = 1, power: int = 1):
    """
    Computes the Diebold-Mariano test statistic to evaluate the predictive accuracy 
    of two models (pred1 vs pred2).
    """
    e1 = np.abs(actual - pred1) ** power
    e2 = np.abs(actual - pred2) ** power
    d = e1 - e2

    T = float(len(d))
    mean_d = np.mean(d)

    def autocovariance(d_array, lag):
        if lag == 0:
            return np.mean((d_array - mean_d)**2)
        return np.mean((d_array[lag:] - mean_d) * (d_array[:-lag] - mean_d))

    gamma = [autocovariance(d, lag) for lag in range(0, h)]
    V_d = gamma[0] + 2 * sum(gamma[1:])

    if V_d == 0: 
        return 0.0, 1.0

    DM_stat = mean_d / np.sqrt(V_d / T)
    p_value = 2 * stats.norm.cdf(-np.abs(DM_stat))
    return DM_stat, p_value

def wilcoxon_test(equity_curve_1: np.ndarray, equity_curve_2: np.ndarray):
    """
    Computes the Wilcoxon Signed-Rank Test to determine if the daily equity distributions
    between two strategies are statistically significantly different.
    """
    try:
        w_stat, w_p = wilcoxon(equity_curve_1, equity_curve_2, zero_method='zsplit')
        return w_stat, w_p
    except ValueError:
        return np.nan, np.nan
