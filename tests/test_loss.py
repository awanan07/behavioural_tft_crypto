import torch
import pytest
from src.loss import AsymmetricHuberLoss

def test_asymmetric_huber_loss_penalty():
    """
    Tests that positive errors (over-predictions leading to financial downside)
    are strictly penalized by lambda compared to negative errors.
    """
    loss_fn = AsymmetricHuberLoss(delta=0.015, loss_aversion_lambda=2.25)
    
    # 1. Under-prediction: predicted 0.01, actual 0.05
    # Error is -0.04 (negative)
    y_pred_under = torch.tensor([0.01])
    target_under = torch.tensor([0.05])
    
    # 2. Over-prediction: predicted 0.05, actual 0.01
    # Error is +0.04 (positive)
    y_pred_over = torch.tensor([0.05])
    target_over = torch.tensor([0.01])
    
    loss_under = loss_fn.loss(y_pred_under, target_under).item()
    loss_over = loss_fn.loss(y_pred_over, target_over).item()
    
    # Both have an absolute error of 0.04. 
    # Because of Prospect Theory, the over-prediction MUST be penalized by exactly 2.25x
    assert loss_over > loss_under, "Over-prediction was not penalized more than under-prediction"
    
    # Check exact ratio
    ratio = loss_over / loss_under
    assert abs(ratio - 2.25) < 1e-5, f"Penalty ratio is {ratio}, expected 2.25"

def test_huber_quadratic_linear_transition():
    """
    Tests that errors below delta use quadratic scaling and above use linear scaling.
    """
    loss_fn = AsymmetricHuberLoss(delta=0.015, loss_aversion_lambda=1.0) # symmetric for pure huber test
    
    y_pred = torch.tensor([0.01, 0.03])
    target = torch.tensor([0.00, 0.00])
    
    losses = loss_fn.loss(y_pred, target)
    
    # 0.01 error is < delta (0.015), so loss = 0.5 * 0.01^2 = 0.00005
    assert abs(losses[0].item() - 0.00005) < 1e-5
    
    # 0.03 error is > delta (0.015), so loss = delta * (error - delta) + 0.5 * delta^2
    # = 0.015 * (0.03 - 0.015) + 0.5 * 0.015^2 = 0.000225 + 0.0001125 = 0.0003375
    assert abs(losses[1].item() - 0.0003375) < 1e-5
