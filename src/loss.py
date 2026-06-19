import torch
from pytorch_forecasting.metrics import MultiHorizonMetric

class AsymmetricHuberLoss(MultiHorizonMetric):
    """
    Asymmetric Huber Loss incorporating Prospect Theory (Kahneman & Tversky, 1979).
    
    In financial forecasting, over-predicting a return (prediction > actual) often leads to 
    taking a long position that results in an unexpected drawdown. Under-predicting 
    results merely in an opportunity cost.
    
    This loss function applies a standard Huber loss, but scales the penalty by 
    a `loss_aversion_lambda` (empirically ~2.25) when the error is positive 
    (i.e., when the model over-predicts).
    """
    def __init__(self, delta: float = 0.015, loss_aversion_lambda: float = 2.25, **kwargs):
        super().__init__(**kwargs)
        self.delta = delta
        self.loss_aversion_lambda = loss_aversion_lambda

    def loss(self, y_pred, target):
        """
        Calculates the asymmetric loss.
        """
        # Calculate raw error
        error = y_pred - target
        
        # Standard Huber calculation
        abs_error = torch.abs(error)
        quadratic = torch.clamp(abs_error, max=self.delta)
        linear = abs_error - quadratic
        huber_loss = 0.5 * quadratic.pow(2) + self.delta * linear
        
        # Prospect Theory penalty matrix
        # If prediction > target (error > 0), multiply loss by lambda
        # If prediction <= target (error <= 0), multiply loss by 1.0
        penalty_weights = torch.where(
            error > 0, 
            torch.tensor(self.loss_aversion_lambda, device=error.device, dtype=error.dtype), 
            torch.tensor(1.0, device=error.device, dtype=error.dtype)
        )
        
        asymmetric_loss = huber_loss * penalty_weights
        
        return asymmetric_loss


class SymmetricHuberLoss(MultiHorizonMetric):
    """
    Model B: Standard Symmetric Huber Loss (Ablation baseline).
    Does not apply Prospect Theory weighting to over-predictions.
    """
    def __init__(self, delta: float = 0.015, **kwargs):
        super().__init__(**kwargs)
        self.delta = delta

    def loss(self, y_pred, target):
        if y_pred.dim() == 3:
            y_pred = y_pred.squeeze(-1)
        error = y_pred - target
        abs_error = torch.abs(error)
        
        return torch.where(
            abs_error <= self.delta, 
            0.5 * (error ** 2), 
            self.delta * abs_error - 0.5 * (self.delta ** 2)
        )


class CustomMSELoss(MultiHorizonMetric):
    """
    Model C/D: Custom Mean Squared Error Loss for standard LSTM baselines.
    Wrapped as a MultiHorizonMetric to interface with PyTorch Forecasting.
    """
    def loss(self, y_pred, target):
        if y_pred.dim() == 3:
            y_pred = y_pred.squeeze(-1)
        return (y_pred - target) ** 2
