"""
FactorVAE Baseline Implementation
Based on: "FactorVAE: A Probabilistic Dynamic Factor Model Based on Variational Autoencoder 
for Predicting Cross-sectional Stock Returns" (Duan et al., 2022)

This is the backbone architecture used in InvariantStock for both the environment-aware
and environment-agnostic prediction modules.

Key Components:
1. Feature Extractor (GRU with attention)
2. Factor Encoder (posterior estimation)
3. Factor Decoder (alpha + beta * factor)
4. Factor Prior (prior estimation via attention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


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


class AttentionLayer(nn.Module):
    """Attention mechanism for aggregating stock information."""
    
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.query = nn.Parameter(torch.randn(hidden_dim))
        self.key_layer = nn.Linear(hidden_dim, hidden_dim)
        self.value_layer = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, stock_latent):
        self.key = self.key_layer(stock_latent)
        self.value = self.value_layer(stock_latent)
        
        attention_weights = torch.matmul(self.query, self.key.transpose(1, 0))
        attention_weights = attention_weights / torch.sqrt(torch.tensor(self.key.shape[0], dtype=torch.float32) + 1e-6)
        attention_weights = self.dropout(attention_weights)
        attention_weights = F.relu(attention_weights)
        attention_weights = F.softmax(attention_weights, dim=0)
        
        if torch.isnan(attention_weights).any() or torch.isinf(attention_weights).any():
            return torch.zeros_like(self.value[0])
        else:
            context_vector = torch.matmul(attention_weights, self.value)
            return context_vector


class FeatureExtractor(nn.Module):
    """
    GRU-based feature extractor that processes historical stock features
    and outputs hidden state representations.
    """
    
    def __init__(self, feat_dim, hidden_dim, num_layers=1):
        super(FeatureExtractor, self).__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.linear = nn.Linear(feat_dim, feat_dim)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(feat_dim, hidden_dim, num_layers, batch_first=True)
        
    def forward(self, x):
        out = self.linear(x)
        out = self.leakyrelu(out)
        stock_latent, _ = self.gru(out)
        return stock_latent[:, -1, :]  # Return last hidden state


class FactorEncoder(nn.Module):
    """
    Encodes stock returns and hidden states into factor posterior distribution.
    Uses portfolio-based factor learning approach.
    """
    
    def __init__(self, factor_dims, num_portfolio, hidden_dim):
        super(FactorEncoder, self).__init__()
        self.factor_dims = factor_dims
        self.linear = nn.Linear(hidden_dim, num_portfolio)
        self.softmax = nn.Softmax(dim=1)
        self.linear2 = nn.Linear(num_portfolio, factor_dims)
        self.softplus = nn.Softplus()

    def mapping_layer(self, portfolio_return):
        mean = self.linear2(portfolio_return.squeeze(1))
        sigma = self.softplus(mean)
        return mean, sigma
    
    def forward(self, stock_latent, returns):
        weights = self.linear(stock_latent)
        weights = self.softmax(weights)
        if returns.dim() == 1:
            returns = returns.unsqueeze(1)
        portfolio_return = torch.mm(weights.transpose(1, 0), returns)
        return self.mapping_layer(portfolio_return)


class AlphaLayer(nn.Module):
    """Computes stock-specific return component (alpha)."""
    
    def __init__(self, hidden_dim):
        super(AlphaLayer, self).__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.leakyrelu = nn.LeakyReLU()
        self.mu_layer = nn.Linear(hidden_dim, 1)
        self.sigma_layer = nn.Linear(hidden_dim, 1)
        self.softplus = nn.Softplus()
        
    def forward(self, stock_latent):
        stock_latent = self.linear1(stock_latent)
        stock_latent = self.leakyrelu(stock_latent)
        alpha_mu = self.mu_layer(stock_latent)
        alpha_sigma = self.sigma_layer(stock_latent)
        return alpha_mu, self.softplus(alpha_sigma)


class BetaLayer(nn.Module):
    """Computes factor exposure (beta) for each stock."""
    
    def __init__(self, hidden_dim, factor_dims):
        super(BetaLayer, self).__init__()
        self.linear1 = nn.Linear(hidden_dim, factor_dims)
    
    def forward(self, stock_latent):
        beta = self.linear1(stock_latent)
        return beta


class FactorDecoder(nn.Module):
    """
    Decodes factor and hidden state into stock return predictions.
    Uses: y = alpha + beta * factor
    """
    
    def __init__(self, alpha_layer, beta_layer):
        super(FactorDecoder, self).__init__()
        self.alpha_layer = alpha_layer
        self.beta_layer = beta_layer
    
    def reparameterize(self, mu, sigma):
        eps = torch.randn_like(sigma)
        return mu + eps * sigma
    
    def forward(self, stock_latent, factor_mu, factor_sigma):
        alpha_mu, alpha_sigma = self.alpha_layer(stock_latent)
        beta = self.beta_layer(stock_latent)

        factor_mu = factor_mu.view(-1, 1)
        factor_sigma = factor_sigma.view(-1, 1)
        factor_sigma[factor_sigma == 0] = 1e-6
        
        mu = alpha_mu + torch.matmul(beta, factor_mu)
        sigma = torch.sqrt(alpha_sigma**2 + torch.matmul(beta**2, factor_sigma**2) + 1e-6)
        return self.reparameterize(mu, sigma)
    
    def predict(self, stock_latent, factor_mu):
        alpha_mu, _ = self.alpha_layer(stock_latent)
        beta = self.beta_layer(stock_latent)
        factor_mu = factor_mu.view(-1, 1)
        mu = alpha_mu + torch.matmul(beta, factor_mu)
        return mu


class FactorPrior(nn.Module):
    """
    Computes factor prior distribution using multi-head attention
    aggregation across all stocks.
    """
    
    def __init__(self, hidden_dim, factor_dim):
        super(FactorPrior, self).__init__()
        self.hidden_dim = hidden_dim
        self.factor_dim = factor_dim
        self.attention_layers = nn.ModuleList([
            AttentionLayer(self.hidden_dim) for _ in range(factor_dim)
        ])
        
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.leakyrelu = nn.LeakyReLU()
        self.mu_layer = nn.Linear(hidden_dim, 1)
        self.sigma_layer = nn.Linear(hidden_dim, 1)
        self.softplus = nn.Softplus()

    def forward(self, stock_latent):
        h_multi = None
        for i in range(self.factor_dim):
            attention_output = self.attention_layers[i](stock_latent)
            if h_multi is None:
                h_multi = attention_output
            else:
                h_multi = torch.cat((h_multi, attention_output), dim=0)
        
        h_multi = h_multi.view(self.factor_dim, -1)
        h_multi = self.linear(h_multi)
        h_multi = self.leakyrelu(h_multi)
        
        pred_mu = self.mu_layer(h_multi)
        pred_sigma = self.sigma_layer(h_multi)
        pred_sigma = self.softplus(pred_sigma)
        
        pred_mu = pred_mu.view(-1)
        pred_sigma = pred_sigma.view(-1)
        return pred_mu, pred_sigma


class FactorVAEModel(nn.Module):
    """
    Complete FactorVAE model combining all components.
    
    This model implements the VAE-based stock return prediction approach
    that learns latent factors from stock returns through a probabilistic
    dynamic factor model.
    
    Args:
        feat_dim: Input feature dimension
        hidden_dim: Hidden state dimension
        factor_dim: Number of latent factors
        device: Device to run on
    """
    
    def __init__(self, feat_dim, hidden_dim, factor_dim, device='auto'):
        super(FactorVAEModel, self).__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.factor_dim = factor_dim
        self.device = get_device(device)
        
        # Initialize components
        self.feature_extractor = FeatureExtractor(feat_dim, hidden_dim)
        self.factor_encoder = FactorEncoder(factor_dim, feat_dim, hidden_dim)
        
        alpha_layer = AlphaLayer(hidden_dim)
        beta_layer = BetaLayer(hidden_dim, factor_dim)
        self.factor_decoder = FactorDecoder(alpha_layer, beta_layer)
        
        self.factor_prior = FactorPrior(hidden_dim, factor_dim)

    @staticmethod
    def KL_Divergence(mu1, sigma1, mu2, sigma2):
        """KL divergence between two Gaussian distributions."""
        sigma2 = torch.clamp(sigma2, min=1e-6)
        sigma1 = torch.clamp(sigma1, min=1e-6)
        kl_div = (torch.log(sigma2 / sigma1) + 
                  (sigma1**2 + (mu1 - mu2)**2) / (2 * sigma2**2) - 0.5).sum()
        return kl_div

    def forward(self, x, returns):
        """
        Forward pass computing loss and predictions.
        
        Args:
            x: Input features [batch, seq_len, feat_dim]
            returns: Ground truth returns [batch, 1]
            
        Returns:
            Tuple of (total_loss, pred_loss, rank_loss, kl_loss, 
                     predictions, factor_mu, factor_sigma, prior_mu, prior_sigma)
        """
        batch_size, seq_length, feat_dim = x.shape
        
        # Ensure returns has shape [batch, 1]
        if returns.dim() == 1:
            returns = returns.unsqueeze(1)
        
        # Extract hidden states
        stock_latent = self.feature_extractor(x)
        
        # Encode to posterior
        factor_mu, factor_sigma = self.factor_encoder(stock_latent, returns)
        
        # Decode predictions
        reconstruction = self.factor_decoder(stock_latent, factor_mu, factor_sigma)
        
        # Compute prior
        pred_mu, pred_sigma = self.factor_prior(stock_latent)

        # Compute importance weights based on ranking
        ranks = torch.ones_like(returns)
        ranks_index = torch.argsort(returns, dim=0)
        ranks[ranks_index, 0] = torch.arange(0, batch_size, dtype=torch.float32).reshape(ranks.shape).to(self.device)
        # Normalize ranks (guard against single-element batches where std is undefined)
        if batch_size > 1:
            ranks = (ranks - torch.mean(ranks)) / (torch.std(ranks) + 1e-6)
        else:
            ranks = ranks - torch.mean(ranks)  # Just center, no std normalization
        ranks = ranks ** 2

        # Prediction loss (weighted MSE)
        reconstruction_loss = F.mse_loss(ranks * reconstruction, ranks * returns)
        
        # KL divergence loss
        if torch.any(pred_sigma == 0):
            pred_sigma[pred_sigma == 0] = 1e-6
        kl_divergence = self.KL_Divergence(factor_mu, factor_sigma, pred_mu, pred_sigma)
        
        # Ranking loss (pairwise hinge loss)
        all_ones = torch.ones(batch_size, 1).to(self.device)
        pre_pw_dif = (torch.matmul(reconstruction, torch.transpose(all_ones, 0, 1)) 
                      - torch.matmul(all_ones, torch.transpose(reconstruction, 0, 1)))
        gt_pw_dif = (torch.matmul(all_ones, torch.transpose(returns, 0, 1)) 
                     - torch.matmul(returns, torch.transpose(all_ones, 0, 1)))
        rank_loss = torch.mean(ranks * F.relu(pre_pw_dif * gt_pw_dif))
        
        # Total VAE loss
        vae_loss = reconstruction_loss + kl_divergence + rank_loss
        
        return (vae_loss, reconstruction_loss, rank_loss, kl_divergence, 
                reconstruction, factor_mu, factor_sigma, pred_mu, pred_sigma)

    def prediction(self, x):
        """
        Make predictions without ground truth (inference mode).
        
        Args:
            x: Input features [batch, seq_len, feat_dim]
            
        Returns:
            Predicted returns [batch, 1]
        """
        stock_latent = self.feature_extractor(x)
        pred_mu, _ = self.factor_prior(stock_latent)
        y_pred = self.factor_decoder.predict(stock_latent, pred_mu)
        return y_pred


class FactorVAEPredictor:
    """
    High-level predictor class for FactorVAE model.
    Handles training, validation, and inference with the backtest engine.
    
    Args:
        feat_dim: Input feature dimension
        hidden_dim: Hidden state dimension
        factor_dim: Number of latent factors
        seq_len: Sequence length for lookback window
        lr: Learning rate
        device: Device to run on
        use_compile: Whether to use torch.compile() for model optimization
    """
    
    def __init__(self, feat_dim, hidden_dim=20, factor_dim=10, seq_len=20, 
                 lr=0.0005, device='auto', use_compile=False):
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.factor_dim = factor_dim
        self.seq_len = seq_len
        self.lr = lr
        self.device = get_device(device)
        
        # Initialize model
        self.model = FactorVAEModel(feat_dim, hidden_dim, factor_dim, self.device)
        self.model.to(self.device)
        
        # Use torch.compile() for better performance on MPS/CUDA
        if use_compile and hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model)
                print("FactorVAE: Using torch.compile() for optimization")
            except Exception as e:
                print(f"FactorVAE: torch.compile() failed, using eager mode: {e}")
        
        # Optimizer and scheduler
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
    def train_epoch(self, dataloader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_pred_loss = 0
        total_rank_loss = 0
        total_kl_loss = 0
        
        with tqdm(total=len(dataloader), desc='Training') as pbar:
            for char, returns in dataloader:
                if char.shape[1] != self.seq_len:
                    pbar.update(1)
                    continue
                    
                inputs = char.float().to(self.device, non_blocking=True)
                labels = returns[:, -1].reshape(-1, 1).float().to(self.device, non_blocking=True)
                
                self.optimizer.zero_grad()
                
                loss, pred_loss, rank_loss, kl_loss, _, _, _, _, _ = self.model(inputs, labels)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item() * inputs.size(0)
                total_pred_loss += pred_loss.item() * inputs.size(0)
                total_rank_loss += rank_loss.item() * inputs.size(0)
                total_kl_loss += kl_loss.item() * inputs.size(0)
                
                pbar.update(1)
        
        n = len(dataloader.dataset)
        return {
            'loss': total_loss / n,
            'pred_loss': total_pred_loss / n,
            'rank_loss': total_rank_loss / n,
            'kl_loss': total_kl_loss / n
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
            labels = returns[:, -1].reshape(-1, 1).float().to(self.device, non_blocking=True)
            batch_size = inputs.shape[0]
            
            loss, _, _, _, _, _, _, _, _ = self.model(inputs, labels)
            pred = self.model.prediction(inputs)
            
            total_loss += loss.item() * batch_size
            
            # Compute RankIC (skip single-element batches where correlation is undefined)
            if batch_size > 1:
                ranks = pred_ranks = torch.ones_like(labels)
                ranks_index = torch.argsort(labels, dim=0)
                ranks[ranks_index, 0] = torch.arange(0, batch_size).reshape(ranks.shape).float().to(self.device)
                ranks = (ranks - torch.mean(ranks)) / (torch.std(ranks) + 1e-6)
                
                pred_ranks_index = torch.argsort(pred, dim=0)
                pred_ranks[pred_ranks_index, 0] = torch.arange(0, batch_size).reshape(ranks.shape).float().to(self.device)
                pred_ranks = (pred_ranks - torch.mean(pred_ranks)) / (torch.std(pred_ranks) + 1e-6)
                
                rankic = (ranks * pred_ranks).mean()
                total_rankic += rankic.item() * batch_size
            count += batch_size
        
        return {
            'loss': total_loss / count,
            'rankic': total_rankic / count
        }
    
    @torch.no_grad()
    def generate_predictions(self, dataloader):
        """Generate predictions for backtest."""
        self.model.eval()
        predictions = []
        
        with tqdm(total=len(dataloader), desc='Generating predictions') as pbar:
            for char, _ in dataloader:
                if char.shape[1] != self.seq_len:
                    pbar.update(1)
                    continue
                    
                inputs = char.float().to(self.device, non_blocking=True)
                pred = self.model.prediction(inputs)
                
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
