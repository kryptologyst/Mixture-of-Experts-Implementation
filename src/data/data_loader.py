"""
Data loading and preprocessing utilities for MoE models.

This module provides data loaders for various datasets and
preprocessing utilities for different data types.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import (
    load_breast_cancer, load_digits, load_wine, load_iris,
    make_classification, make_regression, load_boston
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import DataLoader, Dataset


class TabularDataset(Dataset):
    """Dataset class for tabular data."""
    
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        transform: Optional[Any] = None
    ) -> None:
        """Initialize tabular dataset.
        
        Args:
            X: Input features
            y: Target values
            transform: Optional transform to apply
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) if y.dtype in [np.float32, np.float64] else torch.LongTensor(y)
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        y = self.y[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y


class DataProcessor:
    """Data processor for various data types."""
    
    def __init__(self, task_type: str = "classification") -> None:
        """Initialize data processor.
        
        Args:
            task_type: Type of task ('classification', 'regression')
        """
        self.task_type = task_type
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        
        self.logger = logging.getLogger(__name__)
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit and transform data.
        
        Args:
            X: Input features
            y: Optional target values
            
        Returns:
            Transformed features and targets
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels if classification
        y_encoded = None
        if y is not None and self.task_type == "classification":
            y_encoded = self.label_encoder.fit_transform(y)
        
        self.is_fitted = True
        return X_scaled, y_encoded
    
    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data using fitted scalers.
        
        Args:
            X: Input features
            y: Optional target values
            
        Returns:
            Transformed features and targets
        """
        if not self.is_fitted:
            raise ValueError("Processor must be fitted before transform")
        
        X_scaled = self.scaler.transform(X)
        
        y_encoded = None
        if y is not None and self.task_type == "classification":
            y_encoded = self.label_encoder.transform(y)
        
        return X_scaled, y_encoded


def load_sklearn_dataset(
    dataset_name: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load sklearn datasets.
    
    Args:
        dataset_name: Name of the dataset
        test_size: Test set size ratio
        random_state: Random state for splitting
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    # Load dataset
    if dataset_name == "breast_cancer":
        data = load_breast_cancer()
    elif dataset_name == "digits":
        data = load_digits()
    elif dataset_name == "wine":
        data = load_wine()
    elif dataset_name == "iris":
        data = load_iris()
    elif dataset_name == "boston":
        data = load_boston()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    X, y = data.data, data.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test


def create_synthetic_dataset(
    task_type: str = "classification",
    n_samples: int = 1000,
    n_features: int = 20,
    n_classes: int = 2,
    noise: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic dataset.
    
    Args:
        task_type: Type of task ('classification', 'regression')
        n_samples: Number of samples
        n_features: Number of features
        n_classes: Number of classes (for classification)
        noise: Noise level
        test_size: Test set size ratio
        random_state: Random state
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if task_type == "classification":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_redundant=0,
            n_informative=n_features,
            random_state=random_state
        )
    elif task_type == "regression":
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=noise,
            random_state=random_state
        )
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def load_csv_data(
    file_path: Union[str, Path],
    target_column: str,
    feature_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load data from CSV file.
    
    Args:
        file_path: Path to CSV file
        target_column: Name of target column
        feature_columns: List of feature column names (None for all except target)
        test_size: Test set size ratio
        random_state: Random state for splitting
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    df = pd.read_csv(file_path)
    
    # Select features
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != target_column]
    
    X = df[feature_columns].values
    y = df[target_column].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def create_data_loaders_from_arrays(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders from numpy arrays.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training targets
        y_test: Test targets
        batch_size: Batch size
        val_ratio: Validation set ratio
        random_state: Random state for splitting
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create validation set from training set
    if val_ratio > 0:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_ratio, random_state=random_state
        )
    else:
        X_val, y_val = X_train, y_train
    
    # Create datasets
    train_dataset = TabularDataset(X_train, y_train)
    val_dataset = TabularDataset(X_val, y_val)
    test_dataset = TabularDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def get_dataset_info(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Get dataset information.
    
    Args:
        X: Input features
        y: Target values
        
    Returns:
        Dictionary with dataset information
    """
    info = {
        'n_samples': len(X),
        'n_features': X.shape[1] if X.ndim > 1 else 1,
        'feature_dtype': str(X.dtype),
        'target_dtype': str(y.dtype),
    }
    
    # Target information
    if y.dtype in [np.int32, np.int64]:
        info['n_classes'] = len(np.unique(y))
        info['class_distribution'] = np.bincount(y).tolist()
        info['task_type'] = 'classification'
    else:
        info['target_range'] = [float(y.min()), float(y.max())]
        info['target_mean'] = float(y.mean())
        info['target_std'] = float(y.std())
        info['task_type'] = 'regression'
    
    # Feature information
    if X.ndim > 1:
        info['feature_means'] = X.mean(axis=0).tolist()
        info['feature_stds'] = X.std(axis=0).tolist()
    
    return info


# Example usage
if __name__ == "__main__":
    print("Testing data loading utilities...")
    
    # Test sklearn dataset loading
    X_train, X_test, y_train, y_test = load_sklearn_dataset("breast_cancer")
    print(f"Breast cancer dataset: {X_train.shape}, {y_train.shape}")
    
    # Test synthetic dataset creation
    X_train_syn, X_test_syn, y_train_syn, y_test_syn = create_synthetic_dataset(
        task_type="classification", n_samples=1000, n_features=10
    )
    print(f"Synthetic dataset: {X_train_syn.shape}, {y_train_syn.shape}")
    
    # Test data processor
    processor = DataProcessor(task_type="classification")
    X_scaled, y_encoded = processor.fit_transform(X_train, y_train)
    print(f"Processed data: {X_scaled.shape}, {y_encoded.shape}")
    
    # Test data loaders
    train_loader, val_loader, test_loader = create_data_loaders_from_arrays(
        X_train, X_test, y_train, y_test, batch_size=32
    )
    print(f"Data loaders: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    
    # Test dataset info
    info = get_dataset_info(X_train, y_train)
    print(f"Dataset info: {info}")
    
    print("All data loading tests passed!")
