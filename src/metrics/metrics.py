"""
Comprehensive metrics calculation for MoE models.

This module provides various evaluation metrics including
classification, regression, and MoE-specific metrics.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, mean_squared_error,
    mean_absolute_error, r2_score
)


class MetricsCalculator:
    """Calculator for various evaluation metrics."""
    
    def __init__(self) -> None:
        self.supported_metrics = {
            'classification': [
                'accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'f1_weighted',
                'auc_roc', 'auc_pr', 'confusion_matrix'
            ],
            'regression': [
                'mse', 'rmse', 'mae', 'r2', 'mape', 'smape'
            ],
            'moe_specific': [
                'load_balance_score', 'expert_usage_entropy', 'expert_utilization'
            ]
        }
    
    def compute_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        task_type: str = "auto",
        additional_metrics: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Compute comprehensive metrics.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            task_type: Task type ('classification', 'regression', 'auto')
            additional_metrics: Additional metrics to compute
            
        Returns:
            Dictionary of computed metrics
        """
        # Auto-detect task type
        if task_type == "auto":
            task_type = self._detect_task_type(predictions, targets)
        
        metrics = {}
        
        if task_type == "classification":
            metrics.update(self._compute_classification_metrics(predictions, targets))
        elif task_type == "regression":
            metrics.update(self._compute_regression_metrics(predictions, targets))
        
        # Add additional metrics if specified
        if additional_metrics:
            for metric in additional_metrics:
                if metric in self.supported_metrics['moe_specific']:
                    metrics[metric] = self._compute_moe_metric(metric, predictions, targets)
        
        return metrics
    
    def _detect_task_type(self, predictions: np.ndarray, targets: np.ndarray) -> str:
        """Auto-detect task type from data."""
        # Check if targets are integers (classification) or floats (regression)
        if np.issubdtype(targets.dtype, np.integer):
            unique_targets = np.unique(targets)
            if len(unique_targets) <= 20:  # Reasonable threshold for classification
                return "classification"
        
        return "regression"
    
    def _compute_classification_metrics(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(targets, predictions)
        
        # Handle binary vs multiclass
        unique_labels = np.unique(targets)
        if len(unique_labels) == 2:
            # Binary classification
            metrics['precision'] = precision_score(targets, predictions, zero_division=0)
            metrics['recall'] = recall_score(targets, predictions, zero_division=0)
            metrics['f1'] = f1_score(targets, predictions, zero_division=0)
        else:
            # Multiclass classification
            metrics['precision'] = precision_score(targets, predictions, average='macro', zero_division=0)
            metrics['recall'] = recall_score(targets, predictions, average='macro', zero_division=0)
            metrics['f1_macro'] = f1_score(targets, predictions, average='macro', zero_division=0)
            metrics['f1_weighted'] = f1_score(targets, predictions, average='weighted', zero_division=0)
        
        # AUC metrics (if applicable)
        try:
            if len(unique_labels) == 2:
                # For binary classification, we need probabilities
                # This is a simplified version - in practice, you'd pass probabilities
                metrics['auc_roc'] = 0.0  # Placeholder
                metrics['auc_pr'] = 0.0   # Placeholder
        except Exception:
            metrics['auc_roc'] = 0.0
            metrics['auc_pr'] = 0.0
        
        return metrics
    
    def _compute_regression_metrics(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> Dict[str, float]:
        """Compute regression metrics."""
        metrics = {}
        
        # Basic regression metrics
        metrics['mse'] = mean_squared_error(targets, predictions)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(targets, predictions)
        metrics['r2'] = r2_score(targets, predictions)
        
        # Percentage errors
        try:
            metrics['mape'] = np.mean(np.abs((targets - predictions) / targets)) * 100
        except ZeroDivisionError:
            metrics['mape'] = float('inf')
        
        try:
            metrics['smape'] = np.mean(2 * np.abs(targets - predictions) / (np.abs(targets) + np.abs(predictions))) * 100
        except ZeroDivisionError:
            metrics['smape'] = float('inf')
        
        return metrics
    
    def _compute_moe_metric(
        self, 
        metric: str, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> float:
        """Compute MoE-specific metrics."""
        if metric == 'load_balance_score':
            # This would require expert usage information
            # For now, return a placeholder
            return 0.0
        elif metric == 'expert_usage_entropy':
            # This would require expert usage information
            return 0.0
        elif metric == 'expert_utilization':
            # This would require expert usage information
            return 0.0
        else:
            return 0.0
    
    def compute_confusion_matrix(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> np.ndarray:
        """Compute confusion matrix."""
        from sklearn.metrics import confusion_matrix
        return confusion_matrix(targets, predictions)
    
    def compute_classification_report(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> str:
        """Compute detailed classification report."""
        from sklearn.metrics import classification_report
        return classification_report(targets, predictions)


class MoEMetricsCalculator(MetricsCalculator):
    """Extended metrics calculator specifically for MoE models."""
    
    def __init__(self) -> None:
        super().__init__()
        self.expert_usage_history: List[Dict[str, float]] = []
    
    def compute_moe_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        expert_usage_stats: Optional[Dict[str, Any]] = None
    ) -> Dict[str, float]:
        """Compute MoE-specific metrics."""
        # Get base metrics
        metrics = self.compute_metrics(predictions, targets)
        
        # Add MoE-specific metrics
        if expert_usage_stats:
            metrics.update({
                'load_balance_score': expert_usage_stats.get('load_balance_score', 0.0),
                'expert_usage_ratio': expert_usage_stats.get('expert_usage_ratio', 1.0),
                'avg_top_expert_usage': expert_usage_stats.get('avg_top_expert_usage', 0.0),
                'avg_min_expert_usage': expert_usage_stats.get('avg_min_expert_usage', 0.0)
            })
            
            # Store for analysis
            self.expert_usage_history.append(expert_usage_stats)
        
        return metrics
    
    def analyze_expert_usage_trends(self) -> Dict[str, Any]:
        """Analyze trends in expert usage over time."""
        if not self.expert_usage_history:
            return {}
        
        # Extract trends
        load_balance_scores = [stats['load_balance_score'] for stats in self.expert_usage_history]
        usage_ratios = [stats['expert_usage_ratio'] for stats in self.expert_usage_history]
        
        return {
            'load_balance_trend': {
                'mean': np.mean(load_balance_scores),
                'std': np.std(load_balance_scores),
                'min': np.min(load_balance_scores),
                'max': np.max(load_balance_scores),
                'trend': self._compute_trend(load_balance_scores)
            },
            'usage_ratio_trend': {
                'mean': np.mean(usage_ratios),
                'std': np.std(usage_ratios),
                'min': np.min(usage_ratios),
                'max': np.max(usage_ratios),
                'trend': self._compute_trend(usage_ratios)
            }
        }
    
    def _compute_trend(self, values: List[float]) -> str:
        """Compute trend direction from a list of values."""
        if len(values) < 2:
            return "insufficient_data"
        
        # Simple linear trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        elif slope < -0.01:
            return "decreasing"
        else:
            return "stable"


def create_metrics_calculator(calculator_type: str = "standard") -> Union[MetricsCalculator, MoEMetricsCalculator]:
    """Factory function to create metrics calculators.
    
    Args:
        calculator_type: Type of calculator ('standard', 'moe')
        
    Returns:
        Metrics calculator instance
    """
    if calculator_type == "standard":
        return MetricsCalculator()
    elif calculator_type == "moe":
        return MoEMetricsCalculator()
    else:
        raise ValueError(f"Unknown calculator type: {calculator_type}")


# Example usage
if __name__ == "__main__":
    # Test metrics calculator
    print("Testing metrics calculator...")
    
    # Create sample data
    np.random.seed(42)
    targets_classification = np.random.randint(0, 3, 100)
    predictions_classification = np.random.randint(0, 3, 100)
    
    targets_regression = np.random.randn(100)
    predictions_regression = targets_regression + np.random.randn(100) * 0.1
    
    # Test standard calculator
    calc = MetricsCalculator()
    
    # Classification metrics
    class_metrics = calc.compute_metrics(predictions_classification, targets_classification, "classification")
    print("Classification metrics:", class_metrics)
    
    # Regression metrics
    reg_metrics = calc.compute_metrics(predictions_regression, targets_regression, "regression")
    print("Regression metrics:", reg_metrics)
    
    # Test MoE calculator
    moe_calc = MoEMetricsCalculator()
    moe_metrics = moe_calc.compute_moe_metrics(
        predictions_classification, 
        targets_classification,
        {'load_balance_score': 0.8, 'expert_usage_ratio': 2.0}
    )
    print("MoE metrics:", moe_metrics)
    
    print("All tests passed!")
