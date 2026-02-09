# Baseline implementations for InvariantStock paper comparison
# Contains implementations for:
# 1. FactorVAE - VAE-based stock prediction backbone
# 2. DoubleAdapt - Meta-learning with data and model adaptation
# 3. DVA (Diffusion Variational Autoencoder) - Hierarchical VAE with diffusion

import torch

def get_device(device=None):
    """Get the best available device (MPS for Apple Silicon, CUDA, or CPU).
    
    Returns a torch.device object.
    """
    if device is not None and device != 'auto':
        if isinstance(device, torch.device):
            return device
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

from .factorvae import FactorVAEModel, FactorVAEPredictor
from .doubleadapt import DoubleAdaptModel, DoubleAdaptPredictor
from .dva import DVAModel, DVAPredictor

__all__ = [
    'FactorVAEModel',
    'FactorVAEPredictor',
    'DoubleAdaptModel', 
    'DoubleAdaptPredictor',
    'DVAModel',
    'DVAPredictor'
]
