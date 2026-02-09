"""
DoubleAdapt Baseline Implementation
Based on: "DoubleAdapt: A Meta-learning Approach to Incremental Learning 
for Stock Trend Forecasting" (Zhao et al., KDD 2023)

This implementation adapts DoubleAdapt to work with the InvariantStock backtest engine.
The key idea is to use meta-learning with two adapters:
1. Data Adapter: Adapts features and labels to handle distribution shifts
2. Model Adapter: Provides task-specific parameter initialization

Key Components:
- Feature Adapter: Multi-head feature transformation
- Label Adapter: Multi-head label transformation with inverse
- Incremental learning framework with bi-level optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import copy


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


def cosine_similarity(x1, x2, eps=1e-8):
    """Compute cosine similarity between two tensors."""
    x1 = x1 / (torch.norm(x1, p=2, dim=-1, keepdim=True) + eps)
    x2 = x2 / (torch.norm(x2, p=2, dim=-1, keepdim=True) + eps)
    return x1 @ x2.transpose(0, 1)


class LabelAdaptHeads(nn.Module):
    """Multi-head label adaptation layer."""
    
    def __init__(self, num_head):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, num_head))
        self.bias = nn.Parameter(torch.ones(1, num_head) / 8)
        nn.init.uniform_(self.weight, 0.75, 1.25)

    def forward(self, y, inverse=False):
        if inverse:
            return (y.view(-1, 1) - self.bias) / (self.weight + 1e-9)
        else:
            return (self.weight + 1e-9) * y.view(-1, 1) + self.bias


class LabelAdapter(nn.Module):
    """
    Adapts labels based on input features using multi-head transformation.
    Uses attention-based gating to select appropriate transformation heads.
    """
    
    def __init__(self, x_dim, num_head=4, temperature=4, hid_dim=32):
        super().__init__()
        self.num_head = num_head
        self.linear = nn.Linear(x_dim, hid_dim, bias=False)
        self.P = nn.Parameter(torch.empty(num_head, hid_dim))
        nn.init.kaiming_uniform_(self.P, a=np.sqrt(5))
        self.heads = LabelAdaptHeads(num_head)
        self.temperature = temperature

    def forward(self, x, y, inverse=False):
        v = self.linear(x.reshape(len(x), -1))
        gate = cosine_similarity(v, self.P)
        gate = torch.softmax(gate / self.temperature, -1)
        return (gate * self.heads(y, inverse=inverse)).sum(-1)


class FeatureAdapter(nn.Module):
    """
    Adapts features using multi-head transformation.
    Uses residual connection with attention-based gating.
    """
    
    def __init__(self, in_dim, num_head=4, temperature=4):
        super().__init__()
        self.num_head = num_head
        self.P = nn.Parameter(torch.empty(num_head, in_dim))
        nn.init.kaiming_uniform_(self.P, a=np.sqrt(5))
        self.heads = nn.ModuleList([
            nn.Linear(in_dim, in_dim, bias=True) for _ in range(num_head)
        ])
        self.temperature = temperature

    def forward(self, x):
        s_hat = torch.cat([
            torch.cosine_similarity(x, self.P[i], dim=-1).unsqueeze(-1) 
            for i in range(self.num_head)
        ], -1)
        s = torch.softmax(s_hat / self.temperature, -1).unsqueeze(-1)
        return x + sum([s[..., i, :] * self.heads[i](x) for i in range(self.num_head)])


class GRUModel(nn.Module):
    """GRU-based forecast model."""
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: [batch, seq_len, feat_dim]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add sequence dimension if missing
        out, _ = self.gru(x)
        out = out[:, -1, :]  # Take last hidden state
        return self.fc(out).squeeze(-1)


class MLPModel(nn.Module):
    """MLP-based forecast model for flattened input."""
    
    def __init__(self, input_dim, hidden_dim=256, num_layers=3, dropout=0.1):
        super().__init__()
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim
        
        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        if x.dim() == 3:
            x = x.reshape(x.size(0), -1)
        return self.network(x).squeeze(-1)


class DoubleAdaptModel(nn.Module):
    """
    Complete DoubleAdapt model with data and model adapters.
    
    This model uses meta-learning to adapt to distribution shifts in stock data.
    The data adapter transforms features and labels, while model adapter provides
    good parameter initialization for each incremental learning task.
    
    Args:
        feat_dim: Input feature dimension (per time step)
        seq_len: Sequence length
        hidden_dim: Hidden dimension for forecast model
        num_head: Number of adaptation heads
        temperature: Softmax temperature for gating
        model_type: 'GRU' or 'MLP'
        device: Device to run on
    """
    
    def __init__(self, feat_dim, seq_len=20, hidden_dim=64, num_head=8, 
                 temperature=10, model_type='GRU', device='auto'):
        super().__init__()
        
        self.feat_dim = feat_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_head = num_head
        self.temperature = temperature
        self.device = get_device(device)
        
        # Feature adapter (adapts per-timestep features)
        self.feature_adapter = FeatureAdapter(feat_dim, num_head, temperature)
        
        # Label adapter
        total_dim = feat_dim * seq_len
        self.label_adapter = LabelAdapter(total_dim, num_head, temperature)
        
        # Forecast model
        if model_type == 'GRU':
            self.forecast_model = GRUModel(feat_dim, hidden_dim)
        else:
            self.forecast_model = MLPModel(total_dim, hidden_dim)
        
        self.model_type = model_type
        self.criterion = nn.MSELoss()
        
    def forward(self, x, adapt_x=True, adapt_y=False, y=None, inverse=False):
        """
        Forward pass with optional adaptation.
        
        Args:
            x: Input features [batch, seq_len, feat_dim]
            adapt_x: Whether to adapt features
            adapt_y: Whether to adapt labels/predictions
            y: Labels (for training) or predictions (for inverse transform)
            inverse: If True, apply inverse label transformation
            
        Returns:
            predictions, adapted_x
        """
        # Adapt features
        if adapt_x:
            x_adapted = self.feature_adapter(x)
        else:
            x_adapted = x
        
        # Forward through forecast model
        pred = self.forecast_model(x_adapted)
        
        # Adapt labels/predictions
        if adapt_y and y is not None:
            y_adapted = self.label_adapter(x, y, inverse=inverse)
            return pred, x_adapted, y_adapted
        
        return pred, x_adapted
    
    def adapt_label(self, x, y, inverse=False):
        """Apply label adaptation."""
        return self.label_adapter(x, y, inverse=inverse)


class DoubleAdaptPredictor:
    """
    High-level predictor class for DoubleAdapt model.
    Implements meta-learning based incremental training and inference.
    
    The training process:
    1. Lower-level: Fine-tune forecast model on adapted incremental data
    2. Upper-level: Optimize adapters based on test performance
    
    Args:
        feat_dim: Feature dimension per time step
        seq_len: Sequence length
        hidden_dim: Hidden dimension
        num_head: Number of adaptation heads
        lr: Learning rate for forecast model
        lr_da: Learning rate for data adapter
        adapt_x: Whether to adapt features
        adapt_y: Whether to adapt labels
        device: Device to run on
        use_compile: Whether to use torch.compile() for model optimization
    """
    
    def __init__(self, feat_dim, seq_len=20, hidden_dim=64, num_head=8,
                 lr=0.001, lr_da=0.01, adapt_x=True, adapt_y=True, 
                 reg=0.5, device='auto', use_compile=False):
        self.feat_dim = feat_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.lr_da = lr_da
        self.adapt_x = adapt_x
        self.adapt_y = adapt_y
        self.reg = reg
        self.device = get_device(device)
        
        # Initialize model
        self.model = DoubleAdaptModel(
            feat_dim, seq_len, hidden_dim, num_head, 
            temperature=10, model_type='GRU', device=device
        )
        self.model.to(device)
        
        # Use torch.compile() for better performance on MPS/CUDA
        if use_compile and hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model)
                print("DoubleAdapt: Using torch.compile() for optimization")
            except Exception as e:
                print(f"DoubleAdapt: torch.compile() failed, using eager mode: {e}")
        
        # Separate optimizers for forecast model and adapters
        self.model_optimizer = optim.Adam(
            self.model.forecast_model.parameters(), lr=lr
        )
        
        adapter_params = (list(self.model.feature_adapter.parameters()) + 
                         list(self.model.label_adapter.parameters()))
        self.adapter_optimizer = optim.Adam(adapter_params, lr=lr_da)
        
        self.criterion = nn.MSELoss()
        
    def train_epoch(self, dataloader, step=20):
        """
        Train for one epoch using rolling incremental learning.
        
        Divides data into incremental tasks and performs meta-learning
        style updates on each task.
        """
        self.model.train()
        total_loss = 0
        count = 0
        
        all_data = []
        all_labels = []
        
        # Collect all batches
        for char, returns in dataloader:
            if char.shape[1] != self.seq_len:
                continue
            all_data.append(char)
            all_labels.append(returns[:, -1])
        
        if len(all_data) == 0:
            return {'loss': 0}
        
        # Concatenate all data
        all_data = torch.cat(all_data, dim=0).float().to(self.device, non_blocking=True)
        all_labels = torch.cat(all_labels, dim=0).float().to(self.device, non_blocking=True)
        
        # Create incremental tasks
        n_samples = len(all_data)
        n_tasks = max(1, n_samples // (step * 2))  # Each task has train + test portion
        
        with tqdm(total=n_tasks, desc='Incremental Learning') as pbar:
            for task_idx in range(n_tasks):
                start_idx = task_idx * step * 2
                mid_idx = start_idx + step
                end_idx = min(mid_idx + step, n_samples)
                
                if mid_idx >= n_samples:
                    break
                
                # Split into train (incremental) and test data
                X_train = all_data[start_idx:mid_idx]
                y_train = all_labels[start_idx:mid_idx]
                X_test = all_data[mid_idx:end_idx]
                y_test = all_labels[mid_idx:end_idx]
                
                if len(X_train) == 0 or len(X_test) == 0:
                    pbar.update(1)
                    continue
                
                # Save model state for meta-learning
                model_state = copy.deepcopy(self.model.forecast_model.state_dict())
                
                # Lower-level: Fine-tune on adapted incremental data
                self.model_optimizer.zero_grad()
                
                pred_train, X_train_adapted = self.model(
                    X_train, adapt_x=self.adapt_x
                )
                
                if self.adapt_y:
                    y_train_adapted = self.model.adapt_label(X_train, y_train, inverse=False)
                    loss_train = self.criterion(pred_train, y_train_adapted)
                else:
                    loss_train = self.criterion(pred_train, y_train)
                
                loss_train.backward()
                self.model_optimizer.step()
                
                # Upper-level: Evaluate on test and update adapters
                self.adapter_optimizer.zero_grad()
                
                pred_test, X_test_adapted = self.model(
                    X_test, adapt_x=self.adapt_x
                )
                
                if self.adapt_y:
                    pred_test_final = self.model.adapt_label(
                        X_test, pred_test, inverse=True
                    )
                    loss_test = self.criterion(pred_test_final, y_test)
                    
                    # Regularization loss
                    y_reg = self.model.adapt_label(X_train, y_train, inverse=False)
                    loss_reg = F.mse_loss(y_reg, y_train) * self.reg
                    loss_test = loss_test + loss_reg
                else:
                    loss_test = self.criterion(pred_test, y_test)
                
                loss_test.backward()
                self.adapter_optimizer.step()
                
                # Restore model state (meta-learning style)
                # In practice, we keep the updated state for online learning
                
                total_loss += loss_test.item()
                count += 1
                pbar.update(1)
        
        return {'loss': total_loss / max(count, 1)}
    
    def train_standard(self, dataloader, num_epochs=10):
        """
        Standard training without incremental learning.
        Simpler approach that trains end-to-end.
        """
        self.model.train()
        
        # Combined optimizer
        all_params = list(self.model.parameters())
        optimizer = optim.Adam(all_params, lr=self.lr)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, 
            steps_per_epoch=len(dataloader), 
            epochs=num_epochs,
            pct_start=0.1
        )
        
        for epoch in range(num_epochs):
            epoch_loss = 0
            count = 0
            
            with tqdm(total=len(dataloader), desc=f'Epoch {epoch+1}/{num_epochs}') as pbar:
                for char, returns in dataloader:
                    if char.shape[1] != self.seq_len:
                        pbar.update(1)
                        continue
                    
                    inputs = char.float().to(self.device, non_blocking=True)
                    labels = returns[:, -1].float().to(self.device, non_blocking=True)
                    
                    optimizer.zero_grad()
                    
                    # Forward with adaptation
                    pred, _ = self.model(inputs, adapt_x=self.adapt_x)
                    
                    if self.adapt_y:
                        labels_adapted = self.model.adapt_label(inputs, labels, inverse=False)
                        loss = self.criterion(pred, labels_adapted)
                    else:
                        loss = self.criterion(pred, labels)
                    
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    
                    epoch_loss += loss.item() * inputs.size(0)
                    count += inputs.size(0)
                    pbar.update(1)
            
            print(f"Epoch {epoch+1}: Loss = {epoch_loss / count:.6f}")
        
        return {'loss': epoch_loss / count}
    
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
            
            # Predict with adaptation
            pred, _ = self.model(inputs, adapt_x=self.adapt_x)
            
            if self.adapt_y:
                pred_final = self.model.adapt_label(inputs, pred, inverse=True)
            else:
                pred_final = pred
            
            loss = self.criterion(pred_final, labels)
            total_loss += loss.item() * batch_size
            
            # Compute RankIC
            ranks = torch.argsort(torch.argsort(labels))
            pred_ranks = torch.argsort(torch.argsort(pred_final))
            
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
        """Generate predictions for backtest."""
        self.model.eval()
        predictions = []
        
        with tqdm(total=len(dataloader), desc='Generating predictions') as pbar:
            for char, _ in dataloader:
                if char.shape[1] != self.seq_len:
                    pbar.update(1)
                    continue
                
                inputs = char.float().to(self.device, non_blocking=True)
                
                # Predict with adaptation
                pred, _ = self.model(inputs, adapt_x=self.adapt_x)
                
                if self.adapt_y:
                    pred_final = self.model.adapt_label(inputs, pred, inverse=True)
                else:
                    pred_final = pred
                
                df = pd.DataFrame(pred_final.cpu().numpy(), columns=['pred'])
                predictions.append(df)
                pbar.update(1)
        
        return pd.concat(predictions, ignore_index=True)
    
    def save(self, path):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'adapter_optimizer_state_dict': self.adapter_optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        """Load model state."""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])
        self.adapter_optimizer.load_state_dict(checkpoint['adapter_optimizer_state_dict'])
