"""
DVA (Diffusion Variational Autoencoder) Baseline Implementation
Based on: "Diffusion Variational Autoencoder for Tackling Stochasticity in 
Multi-Step Regression Stock Price Prediction" (Koa et al., 2023)

This implementation adapts DVA to work with the InvariantStock backtest engine.
The key idea is to use a hierarchical VAE with diffusion process to handle
stochasticity in stock price prediction.

Key Components:
1. Hierarchical VAE (based on NVAE) for sequence generation
2. Diffusion process for input/target augmentation
3. Denoising score matching for robust predictions

Note: For backtest evaluation, we only use the first element of the predicted 
return sequence for each stock (as mentioned in the InvariantStock paper).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import math


def get_device(device=None):
    """Get the best available device (MPS for Apple Silicon, CUDA, or CPU)."""
    if device is not None and device != 'auto':
        return device
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def get_beta_schedule(schedule_type, beta_start, beta_end, num_steps):
    """
    Generate beta schedule for diffusion process.
    
    Args:
        schedule_type: 'linear' or 'cosine'
        beta_start: Starting beta value
        beta_end: Ending beta value
        num_steps: Number of diffusion steps
    """
    if schedule_type == 'linear':
        return np.linspace(beta_start, beta_end, num_steps)
    elif schedule_type == 'cosine':
        steps = np.arange(num_steps + 1) / num_steps
        alpha_bar = np.cos((steps + 0.008) / 1.008 * np.pi / 2) ** 2
        betas = np.minimum(1 - alpha_bar[1:] / alpha_bar[:-1], 0.999)
        return betas
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")


class DataEmbedding(nn.Module):
    """
    Embeds input time series with temporal features.
    """
    
    def __init__(self, input_dim, embed_dim, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(input_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mark=None):
        # x: [batch, seq_len, input_dim]
        out = self.value_embedding(x)
        return self.dropout(out)


class ResidualBlock(nn.Module):
    """Residual block for encoder/decoder."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride),
                nn.BatchNorm1d(out_channels)
            )
        
        self.activation = nn.SiLU()  # Swish activation
        
    def forward(self, x):
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out + residual * 0.1
        out = self.activation(out)
        
        return out


class SimpleEncoder(nn.Module):
    """
    Simplified encoder that extracts latent features from input sequence.
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_latent=8):
        super().__init__()
        self.num_latent = num_latent
        self.hidden_dim = hidden_dim
        
        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        
        # Latent projection
        self.mu_proj = nn.Linear(hidden_dim, num_latent)
        self.logvar_proj = nn.Linear(hidden_dim, num_latent)
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
            
        Returns:
            (mu, log_sigma) for latent distribution
        """
        # Pool over sequence
        x_pooled = x.mean(dim=1)  # [batch, input_dim]
        
        h = self.encoder(x_pooled)  # [batch, hidden_dim]
        
        mu = self.mu_proj(h)  # [batch, num_latent]
        log_sigma = self.logvar_proj(h)  # [batch, num_latent]
        
        return mu, log_sigma


class SimpleDecoder(nn.Module):
    """
    Simplified decoder that generates predictions from latent variables.
    """
    
    def __init__(self, hidden_dim=64, num_latent=8, output_dim=1, pred_len=1):
        super().__init__()
        self.pred_len = pred_len
        
        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(num_latent + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        
        # Output projection
        self.mu_proj = nn.Linear(hidden_dim, pred_len)
        self.logvar_proj = nn.Linear(hidden_dim, pred_len)
        
    def forward(self, z, context):
        """
        Args:
            z: Latent variable [batch, num_latent]
            context: Context from encoder [batch, hidden_dim]
            
        Returns:
            (mu, log_sigma) for predicted sequence
        """
        h = torch.cat([z, context], dim=-1)
        h = self.decoder(h)
        
        mu = self.mu_proj(h)
        log_sigma = self.logvar_proj(h)
        
        return mu, log_sigma


class GaussianDiffusion(nn.Module):
    """
    Gaussian diffusion process for adding noise to sequences.
    """
    
    def __init__(self, num_steps=100, beta_start=0.0001, beta_end=0.02, 
                 schedule='linear', scale=0.1):
        super().__init__()
        self.num_steps = num_steps
        self.scale = scale
        
        # Generate beta schedule
        betas = get_beta_schedule(schedule, beta_start, beta_end, num_steps)
        
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        
        # Register buffers
        self.register_buffer('betas', torch.tensor(betas, dtype=torch.float32))
        self.register_buffer('alphas', torch.tensor(alphas, dtype=torch.float32))
        self.register_buffer('alphas_cumprod', torch.tensor(alphas_cumprod, dtype=torch.float32))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(torch.tensor(alphas_cumprod, dtype=torch.float32)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', 
                           torch.sqrt(1.0 - torch.tensor(alphas_cumprod, dtype=torch.float32)))
        
    def add_noise(self, x, t):
        """
        Add noise to x at timestep t.
        
        Args:
            x: Input tensor
            t: Timestep indices
            
        Returns:
            Noisy tensor, noise
        """
        noise = torch.randn_like(x) * self.scale
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        
        x_noisy = sqrt_alpha * x + sqrt_one_minus_alpha * noise
        
        return x_noisy, noise


class ScoreNetwork(nn.Module):
    """
    Score network for denoising score matching.
    Estimates the gradient of log probability.
    """
    
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(hidden_dim, hidden_dim),
            ResidualBlock(hidden_dim, hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, input_dim, 1)
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch, dim, seq_len]
            
        Returns:
            Score estimate
        """
        return self.network(x)


class DVAModel(nn.Module):
    """
    Complete DVA (Diffusion Variational Autoencoder) model.
    
    Combines VAE with diffusion process for robust stock return prediction.
    Uses a simplified architecture for compatibility.
    
    Args:
        input_dim: Input feature dimension
        hidden_dim: Hidden dimension
        num_layers: Number of layers (not used in simplified version)
        num_latent: Latent dimension
        seq_len: Input sequence length
        pred_len: Prediction sequence length
        diff_steps: Number of diffusion steps
        device: Device to run on
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_latent=8,
                 seq_len=20, pred_len=1, diff_steps=100, device='auto'):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.diff_steps = diff_steps
        self.device = get_device(device)
        self.num_latent = num_latent
        
        # Data embedding
        self.embedding = DataEmbedding(input_dim, hidden_dim)
        
        # RNN for temporal encoding
        self.rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Simplified VAE components
        self.encoder = SimpleEncoder(hidden_dim, hidden_dim, num_latent)
        self.decoder = SimpleDecoder(hidden_dim, num_latent, output_dim=1, pred_len=pred_len)
        
        # Diffusion process
        self.diffusion = GaussianDiffusion(
            num_steps=diff_steps,
            beta_start=0.0001,
            beta_end=0.02,
            scale=0.1
        )
        
        # Score network for denoising (simplified)
        self.score_net = nn.Sequential(
            nn.Linear(pred_len, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, pred_len)
        )
        
        # Direct prediction head (for inference)
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, pred_len)
        )
        
    def reparameterize(self, mu, log_sigma):
        """Sample from Gaussian using reparameterization trick."""
        std = torch.exp(0.5 * log_sigma)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, y=None, t=None):
        """
        Forward pass for training.
        
        Args:
            x: Input features [batch, seq_len, input_dim]
            y: Target returns [batch] or [batch, pred_len] (optional, for training)
            t: Diffusion timestep (optional, sampled if not provided)
            
        Returns:
            Dictionary containing loss components and predictions
        """
        batch_size = x.shape[0]
        
        # Embed input
        x_embed = self.embedding(x)
        
        # Temporal encoding
        rnn_out, _ = self.rnn(x_embed)
        context = rnn_out[:, -1, :]  # Last hidden state [batch, hidden_dim]
        
        # Encode to latent
        mu, log_sigma = self.encoder(rnn_out)
        z = self.reparameterize(mu, log_sigma)
        
        # KL divergence with standard normal prior
        kl_loss = -0.5 * torch.sum(1 + log_sigma - mu.pow(2) - log_sigma.exp(), dim=1).mean()
        
        # Decode predictions
        pred_mu, pred_log_sigma = self.decoder(z, context)
        
        if y is None:
            # Inference mode
            return {
                'pred': pred_mu,
                'pred_sigma': torch.exp(pred_log_sigma)
            }
        
        # Ensure y has correct shape
        if y.dim() == 1:
            y = y.unsqueeze(1)  # [batch, 1]
        
        # Training mode - compute losses
        # Sample diffusion timestep
        if t is None:
            t = torch.randint(0, self.diff_steps, (batch_size,), device=x.device)
        
        # Add noise to target
        y_noisy, noise = self.diffusion.add_noise(y.unsqueeze(1), t)
        y_noisy = y_noisy.squeeze(1)  # [batch, pred_len]
        
        # Reconstruction loss
        recon_loss = F.mse_loss(pred_mu, y_noisy)
        
        # Negative log-likelihood loss
        pred_sigma = torch.exp(pred_log_sigma)
        nll_loss = 0.5 * (torch.log(pred_sigma.pow(2) + 1e-6) + 
                         (y - pred_mu).pow(2) / (pred_sigma.pow(2) + 1e-6)).mean()
        
        # Denoising score matching loss (simplified)
        pred_noisy = pred_mu + torch.randn_like(pred_mu) * 0.1
        score = self.score_net(pred_noisy)
        
        sigma_t = self.diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        dsm_loss = ((y - pred_noisy + score * sigma_t.pow(2)).pow(2) * sigma_t).mean()
        
        total_loss = recon_loss + 0.5 * kl_loss + 0.5 * dsm_loss + 0.1 * nll_loss
        
        return {
            'loss': total_loss,
            'recon_loss': recon_loss,
            'kl_loss': kl_loss,
            'dsm_loss': dsm_loss,
            'nll_loss': nll_loss,
            'pred': pred_mu
        }
    
    def predict(self, x):
        """
        Make predictions (inference mode).
        
        Args:
            x: Input features [batch, seq_len, input_dim]
            
        Returns:
            Predicted returns [batch, 1] (first step only for backtest)
        """
        # Embed and encode
        x_embed = self.embedding(x)
        rnn_out, _ = self.rnn(x_embed)
        context = rnn_out[:, -1, :]  # [batch, hidden_dim]
        
        # Direct prediction path
        direct_pred = self.pred_head(context)  # [batch, pred_len]
        
        # VAE path (use mean, no sampling)
        mu, _ = self.encoder(rnn_out)
        vae_mu, _ = self.decoder(mu, context)
        
        # Combine predictions
        combined_pred = 0.5 * direct_pred + 0.5 * vae_mu
        
        # Apply score correction
        score = self.score_net(combined_pred)
        corrected_pred = combined_pred - score * 0.1
        
        # Return first prediction only (for backtest compatibility)
        return corrected_pred[:, 0:1]


class DVAPredictor:
    """
    High-level predictor class for DVA model.
    Handles training, validation, and inference with the backtest engine.
    
    Note: For backtest evaluation, only the first element of the predicted
    return sequence is used (as specified in the InvariantStock paper).
    
    Args:
        feat_dim: Input feature dimension
        hidden_dim: Hidden dimension
        seq_len: Input sequence length
        pred_len: Prediction length (default 1 for single-step)
        diff_steps: Number of diffusion steps
        lr: Learning rate
        zeta: Weight for KL loss
        eta: Weight for DSM loss
        device: Device to run on
        use_compile: Whether to use torch.compile() for model optimization
    """
    
    def __init__(self, feat_dim, hidden_dim=64, seq_len=20, pred_len=1,
                 diff_steps=100, lr=0.0005, zeta=0.5, eta=1.0, device='auto',
                 use_compile=False):
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.lr = lr
        self.zeta = zeta
        self.eta = eta
        self.device = get_device(device)
        
        # Initialize model
        self.model = DVAModel(
            input_dim=feat_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_latent=8,
            seq_len=seq_len,
            pred_len=pred_len,
            diff_steps=diff_steps,
            device=self.device
        )
        self.model.to(self.device)
        
        # Use torch.compile() for better performance on MPS/CUDA
        if use_compile and hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model)
                print("DVA: Using torch.compile() for optimization")
            except Exception as e:
                print(f"DVA: torch.compile() failed, using eager mode: {e}")
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=lr, 
            betas=(0.9, 0.95),
            weight_decay=0.0001
        )
        
        self.criterion = nn.MSELoss()
        
    def train_epoch(self, dataloader):
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        total_recon = 0
        total_kl = 0
        total_dsm = 0
        count = 0
        
        with tqdm(total=len(dataloader), desc='Training DVA') as pbar:
            for char, returns in dataloader:
                if char.shape[1] != self.seq_len:
                    pbar.update(1)
                    continue
                
                inputs = char.float().to(self.device, non_blocking=True)
                labels = returns[:, -1].float().to(self.device, non_blocking=True)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                output = self.model(inputs, labels)
                
                loss = output['loss']
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                self.optimizer.step()
                
                total_loss += loss.item() * inputs.size(0)
                total_recon += output['recon_loss'].item() * inputs.size(0)
                total_kl += output['kl_loss'].item() * inputs.size(0)
                total_dsm += output['dsm_loss'].item() * inputs.size(0)
                count += inputs.size(0)
                
                pbar.update(1)
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'recon': f"{output['recon_loss'].item():.4f}"
                })
        
        return {
            'loss': total_loss / count,
            'recon_loss': total_recon / count,
            'kl_loss': total_kl / count,
            'dsm_loss': total_dsm / count
        }
    
    @torch.no_grad()
    def validate(self, dataloader):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        total_rankic = 0
        count = 0
        
        for char, returns in dataloader:
            if char.shape[1] != self.seq_len:
                continue
            
            inputs = char.float().to(self.device, non_blocking=True)
            labels = returns[:, -1].float().to(self.device, non_blocking=True)
            batch_size = inputs.size(0)
            
            # Predict
            pred = self.model.predict(inputs).squeeze(-1)
            
            # MSE loss
            loss = self.criterion(pred, labels)
            total_loss += loss.item() * batch_size
            
            # Compute RankIC
            ranks = torch.argsort(torch.argsort(labels))
            pred_ranks = torch.argsort(torch.argsort(pred))
            
            ranks_norm = (ranks.float() - ranks.float().mean()) / (ranks.float().std() + 1e-6)
            pred_ranks_norm = (pred_ranks.float() - pred_ranks.float().mean()) / (pred_ranks.float().std() + 1e-6)
            
            rankic = (ranks_norm * pred_ranks_norm).mean()
            total_rankic += rankic.item() * batch_size
            count += batch_size
        
        return {
            'loss': total_loss / max(count, 1),
            'rankic': total_rankic / max(count, 1)
        }
    
    @torch.no_grad()
    def generate_predictions(self, dataloader):
        """
        Generate predictions for backtest.
        Returns only the first predicted return for each stock.
        """
        self.model.eval()
        predictions = []
        
        with tqdm(total=len(dataloader), desc='Generating predictions') as pbar:
            for char, _ in dataloader:
                if char.shape[1] != self.seq_len:
                    pbar.update(1)
                    continue
                
                inputs = char.float().to(self.device, non_blocking=True)
                
                # Predict (returns first step only)
                pred = self.model.predict(inputs)
                
                df = pd.DataFrame(pred.cpu().numpy(), columns=['pred'])
                predictions.append(df)
                pbar.update(1)
        
        return pd.concat(predictions, ignore_index=True)
    
    def save(self, path):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        """Load model state."""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
