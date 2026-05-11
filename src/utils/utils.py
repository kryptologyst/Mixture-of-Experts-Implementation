"""
Utility functions for MoE models.

This module provides common utility functions including
device management, seeding, data loading, and visualization.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for deterministic behavior
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification ('auto', 'cpu', 'cuda', 'mps')
        
    Returns:
        PyTorch device
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    device_obj = torch.device(device)
    
    # Log device information
    logger = logging.getLogger(__name__)
    logger.info(f"Using device: {device_obj}")
    
    if device_obj.type == "cuda":
        logger.info(f"CUDA device: {torch.cuda.get_device_name()}")
        logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif device_obj.type == "mps":
        logger.info("Using Apple Silicon GPU (MPS)")
    
    return device_obj


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def get_model_size(model: nn.Module) -> Dict[str, float]:
    """Get model size information.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with size information in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    
    return {
        'total_size_mb': size_all_mb,
        'param_size_mb': param_size / 1024**2,
        'buffer_size_mb': buffer_size / 1024**2
    }


class SimpleDataset(Dataset):
    """Simple dataset wrapper for numpy arrays."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        """Initialize dataset.
        
        Args:
            X: Input features
            y: Target values
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) if y.dtype == np.float64 else torch.LongTensor(y)
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def create_data_loaders(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders.
    
    Args:
        X: Input features
        y: Target values
        batch_size: Batch size
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_seed: Random seed for splitting
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Set seed for reproducible splits
    set_seed(random_seed)
    
    # Create dataset
    dataset = SimpleDataset(X, y)
    
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def save_model(model: nn.Module, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None) -> None:
    """Save model with metadata.
    
    Args:
        model: PyTorch model
        path: Save path
        metadata: Additional metadata to save
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'model_config': getattr(model, 'config', {}),
    }
    
    if metadata:
        save_dict.update(metadata)
    
    torch.save(save_dict, path)


def load_model(path: Union[str, Path], model_class: type, **kwargs) -> nn.Module:
    """Load model from checkpoint.
    
    Args:
        path: Model path
        model_class: Model class to instantiate
        **kwargs: Additional arguments for model creation
        
    Returns:
        Loaded model
    """
    checkpoint = torch.load(path, map_location='cpu')
    
    # Create model instance
    model = model_class(**kwargs)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model


def create_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a logger with consistent formatting.
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def format_time(seconds: float) -> str:
    """Format time in a human-readable way.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def format_number(num: Union[int, float]) -> str:
    """Format large numbers in a human-readable way.
    
    Args:
        num: Number to format
        
    Returns:
        Formatted number string
    """
    if num < 1000:
        return str(num)
    elif num < 1000000:
        return f"{num/1000:.1f}K"
    elif num < 1000000000:
        return f"{num/1000000:.1f}M"
    else:
        return f"{num/1000000000:.1f}B"


def validate_config(config: Dict[str, Any], required_keys: List[str]) -> None:
    """Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary
        required_keys: List of required keys
        
    Raises:
        ValueError: If required keys are missing
    """
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise ValueError(f"Missing required config keys: {missing_keys}")


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """Merge configuration dictionaries.
    
    Args:
        base_config: Base configuration
        override_config: Override configuration
        
    Returns:
        Merged configuration
    """
    merged = base_config.copy()
    merged.update(override_config)
    return merged


def get_git_info() -> Dict[str, str]:
    """Get git repository information.
    
    Returns:
        Dictionary with git information
    """
    try:
        import subprocess
        
        # Get current commit hash
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], 
            stderr=subprocess.DEVNULL
        ).decode('utf-8').strip()
        
        # Get current branch
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode('utf-8').strip()
        
        return {
            'commit_hash': commit_hash,
            'branch': branch,
            'is_dirty': subprocess.check_output(
                ['git', 'status', '--porcelain']
            ).decode('utf-8').strip() != ''
        }
    except Exception:
        return {
            'commit_hash': 'unknown',
            'branch': 'unknown',
            'is_dirty': False
        }


# Example usage
if __name__ == "__main__":
    print("Testing utility functions...")
    
    # Test seeding
    set_seed(42)
    print("Seeding test passed")
    
    # Test device detection
    device = get_device("auto")
    print(f"Device: {device}")
    
    # Test parameter counting
    import torch.nn as nn
    model = nn.Linear(10, 5)
    param_counts = count_parameters(model)
    print(f"Parameter counts: {param_counts}")
    
    # Test data loaders
    X = np.random.randn(1000, 10)
    y = np.random.randint(0, 2, 1000)
    train_loader, val_loader, test_loader = create_data_loaders(X, y)
    print(f"Data loaders created: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    
    print("All utility tests passed!")
