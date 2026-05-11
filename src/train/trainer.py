"""
Training and evaluation framework for Mixture of Experts models.

This module provides comprehensive training loops, evaluation metrics,
and experiment tracking for MoE models.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import MetricsCalculator
from .utils import set_seed, get_device


class MoETrainer:
    """Trainer class for Mixture of Experts models.
    
    Args:
        model: MoE model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        save_dir: Directory to save checkpoints
        log_interval: Logging interval
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = "auto",
        save_dir: str = "checkpoints",
        log_interval: int = 100
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = get_device(device)
        self.save_dir = Path(save_dir)
        self.log_interval = log_interval
        
        # Move model to device
        self.model.to(self.device)
        
        # Create save directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metrics calculator
        self.metrics_calculator = MetricsCalculator()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_metrics: List[Dict[str, float]] = []
        self.val_metrics: List[Dict[str, float]] = []
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_load_balance_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output, aux_outputs = self.model(data)
            
            # Compute main loss
            main_loss = self.criterion(output, target)
            
            # Add load balancing loss
            load_balance_loss = aux_outputs.get('load_balance_loss', torch.tensor(0.0))
            total_loss_batch = main_loss + load_balance_loss
            
            # Backward pass
            total_loss_batch.backward()
            self.optimizer.step()
            
            # Accumulate metrics
            total_loss += main_loss.item()
            all_load_balance_losses.append(load_balance_loss.item())
            
            # Store predictions for metrics
            if output.dim() == 1 or output.size(1) == 1:
                # Regression or binary classification
                predictions = output.squeeze()
            else:
                # Multi-class classification
                predictions = torch.argmax(output, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'Loss': f'{main_loss.item():.4f}',
                    'LB Loss': f'{load_balance_loss.item():.4f}',
                    'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
                })
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        avg_load_balance_loss = np.mean(all_load_balance_losses)
        
        metrics = self.metrics_calculator.compute_metrics(
            np.array(all_predictions), np.array(all_targets)
        )
        metrics['load_balance_loss'] = avg_load_balance_loss
        
        return avg_loss, metrics
    
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_load_balance_losses = []
        
        with torch.no_grad():
            for data, target in tqdm(self.val_loader, desc="Validation"):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output, aux_outputs = self.model(data)
                
                # Compute loss
                main_loss = self.criterion(output, target)
                load_balance_loss = aux_outputs.get('load_balance_loss', torch.tensor(0.0))
                
                total_loss += main_loss.item()
                all_load_balance_losses.append(load_balance_loss.item())
                
                # Store predictions
                if output.dim() == 1 or output.size(1) == 1:
                    predictions = output.squeeze()
                else:
                    predictions = torch.argmax(output, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Compute metrics
        avg_loss = total_loss / len(self.val_loader)
        avg_load_balance_loss = np.mean(all_load_balance_losses)
        
        metrics = self.metrics_calculator.compute_metrics(
            np.array(all_predictions), np.array(all_targets)
        )
        metrics['load_balance_loss'] = avg_load_balance_loss
        
        return avg_loss, metrics
    
    def train(self, num_epochs: int, early_stopping_patience: int = 10) -> Dict[str, Any]:
        """Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            
        Returns:
            Training history dictionary
        """
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        start_time = time.time()
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_metrics = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate()
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_metrics.append(train_metrics)
            self.val_metrics.append(val_metrics)
            
            # Log epoch results
            self.logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Val Acc: {val_metrics.get('accuracy', 0):.4f}"
            )
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        self.logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Save final checkpoint
        self.save_checkpoint(epoch, is_best=False)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics,
            'best_val_loss': self.best_val_loss,
            'training_time': training_time,
            'total_epochs': epoch + 1
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest checkpoint
        torch.save(checkpoint, self.save_dir / 'latest_checkpoint.pth')
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best_checkpoint.pth')
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.train_metrics = checkpoint['train_metrics']
        self.val_metrics = checkpoint['val_metrics']
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")


class MoEEvaluator:
    """Evaluator class for MoE models with comprehensive analysis."""
    
    def __init__(self, model: nn.Module, device: str = "auto") -> None:
        self.model = model
        self.device = get_device(device)
        self.model.to(self.device)
        self.model.eval()
        
        self.metrics_calculator = MetricsCalculator()
    
    def evaluate(
        self, 
        data_loader: DataLoader,
        return_predictions: bool = False
    ) -> Dict[str, Any]:
        """Comprehensive evaluation of the MoE model.
        
        Args:
            data_loader: Data loader for evaluation
            return_predictions: Whether to return predictions
            
        Returns:
            Dictionary with evaluation results
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_outputs = []
        expert_usage_stats = []
        
        with torch.no_grad():
            for data, target in tqdm(data_loader, desc="Evaluating"):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output, aux_outputs = self.model(data)
                
                # Store outputs
                all_outputs.extend(output.cpu().numpy())
                
                # Get predictions
                if output.dim() == 1 or output.size(1) == 1:
                    predictions = output.squeeze()
                else:
                    predictions = torch.argmax(output, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                
                # Collect expert usage statistics
                if hasattr(self.model, 'get_expert_usage_stats'):
                    stats = self.model.get_expert_usage_stats(data)
                    expert_usage_stats.append(stats)
        
        # Convert to numpy arrays
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        outputs = np.array(all_outputs)
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_metrics(predictions, targets)
        
        # Expert usage analysis
        expert_analysis = self._analyze_expert_usage(expert_usage_stats)
        
        results = {
            'metrics': metrics,
            'expert_analysis': expert_analysis,
            'num_samples': len(targets)
        }
        
        if return_predictions:
            results['predictions'] = predictions
            results['targets'] = targets
            results['outputs'] = outputs
        
        return results
    
    def _analyze_expert_usage(self, usage_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze expert usage patterns."""
        if not usage_stats:
            return {}
        
        # Aggregate statistics
        all_load_balance_scores = [stats['load_balance_score'] for stats in usage_stats]
        all_top_expert_usage = [stats['top_expert_usage'] for stats in usage_stats]
        all_min_expert_usage = [stats['min_expert_usage'] for stats in usage_stats]
        
        return {
            'avg_load_balance_score': np.mean(all_load_balance_scores),
            'std_load_balance_score': np.std(all_load_balance_scores),
            'avg_top_expert_usage': np.mean(all_top_expert_usage),
            'avg_min_expert_usage': np.mean(all_min_expert_usage),
            'expert_usage_ratio': np.mean(all_top_expert_usage) / np.mean(all_min_expert_usage)
        }
    
    def compare_experts(self, data_loader: DataLoader) -> Dict[str, Any]:
        """Compare individual expert performance."""
        self.model.eval()
        
        # This would require modifying the model to expose individual expert outputs
        # For now, return placeholder
        return {
            'note': 'Individual expert comparison requires model modification',
            'suggestion': 'Implement expert_outputs method in MoE model'
        }


def create_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any]
) -> MoETrainer:
    """Factory function to create a MoE trainer.
    
    Args:
        model: MoE model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        
    Returns:
        Configured MoE trainer
    """
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 1e-3),
        weight_decay=config.get('weight_decay', 1e-4)
    )
    
    # Create scheduler
    scheduler = None
    if config.get('use_scheduler', False):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
    
    # Create criterion
    if config.get('task_type', 'classification') == 'classification':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()
    
    return MoETrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config.get('device', 'auto'),
        save_dir=config.get('save_dir', 'checkpoints'),
        log_interval=config.get('log_interval', 100)
    )
