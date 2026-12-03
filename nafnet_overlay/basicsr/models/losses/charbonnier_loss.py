"""Charbonnier loss for NAFNet/BasicSR.

    L = sqrt((y - y_hat)^2 + eps)

Behaves like L2 for small residuals and like L1 for large ones. On Meme200
(20 cycles) it gave +0.05 dB PSNR / +0.001 SSIM over NAFNet's default PSNRLoss.

Registered by adding ``from .charbonnier_loss import CharbonnierLoss`` to
``basicsr/models/losses/__init__.py`` (scripts/install_into_nafnet.py does it).
"""

import torch
from torch import nn

from basicsr.models.losses.loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def charbonnier_loss(pred, target, eps=1e-3):
    return torch.sqrt((pred - target) ** 2 + eps)


class CharbonnierLoss(nn.Module):
    """Charbonnier loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): Added inside the square root for stability. Default: 1e-3.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-3):
        super().__init__()
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * charbonnier_loss(
            pred, target, weight, reduction=self.reduction, eps=self.eps)
