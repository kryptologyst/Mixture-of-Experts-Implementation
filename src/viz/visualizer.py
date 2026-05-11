"""
Visualization utilities for MoE models.

This module provides comprehensive visualization tools for
analyzing MoE model behavior, expert usage, and performance.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.figure import Figure

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class MoEVisualizer:
    """Visualizer for MoE model analysis."""
    
    def __init__(self, save_dir: str = "assets") -> None:
        """Initialize visualizer.
        
        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
    
    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ) -> Figure:
        """Plot training history.
        
        Args:
            history: Training history dictionary
            save_path: Optional save path
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Loss curves
        axes[0, 0].plot(history['train_losses'], label='Train Loss', color='blue')
        axes[0, 0].plot(history['val_losses'], label='Validation Loss', color='red')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy curves (if available)
        if 'train_metrics' in history and history['train_metrics']:
            train_acc = [m.get('accuracy', 0) for m in history['train_metrics']]
            val_acc = [m.get('accuracy', 0) for m in history['val_metrics']]
            
            axes[0, 1].plot(train_acc, label='Train Accuracy', color='blue')
            axes[0, 1].plot(val_acc, label='Validation Accuracy', color='red')
            axes[0, 1].set_title('Accuracy Curves')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # F1 curves (if available)
        if 'train_metrics' in history and history['train_metrics']:
            train_f1 = [m.get('f1', 0) for m in history['train_metrics']]
            val_f1 = [m.get('f1', 0) for m in history['val_metrics']]
            
            axes[1, 0].plot(train_f1, label='Train F1', color='blue')
            axes[1, 0].plot(val_f1, label='Validation F1', color='red')
            axes[1, 0].set_title('F1 Score Curves')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('F1 Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning rate (if available)
        axes[1, 1].text(0.5, 0.5, 'Learning Rate\n(Not Available)', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Learning Rate Schedule')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(self.save_dir / save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Training history plot saved to {save_path}")
        
        return fig
    
    def plot_expert_usage(
        self,
        expert_usage_stats: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> Figure:
        """Plot expert usage statistics.
        
        Args:
            expert_usage_stats: Expert usage statistics
            save_path: Optional save path
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Expert Usage Analysis', fontsize=16)
        
        # Expert usage distribution
        if 'expert_usage' in expert_usage_stats:
            expert_usage = expert_usage_stats['expert_usage']
            axes[0, 0].bar(range(len(expert_usage)), expert_usage)
            axes[0, 0].set_title('Expert Usage Distribution')
            axes[0, 0].set_xlabel('Expert Index')
            axes[0, 0].set_ylabel('Usage Probability')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Expert selection frequency
        if 'expert_selection_freq' in expert_usage_stats:
            selection_freq = expert_usage_stats['expert_selection_freq']
            axes[0, 1].bar(range(len(selection_freq)), selection_freq)
            axes[0, 1].set_title('Expert Selection Frequency')
            axes[0, 1].set_xlabel('Expert Index')
            axes[0, 1].set_ylabel('Selection Frequency')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Load balance score over time (placeholder)
        axes[1, 0].text(0.5, 0.5, f'Load Balance Score:\n{expert_usage_stats.get("load_balance_score", 0):.4f}', 
                       ha='center', va='center', transform=axes[1, 0].transAxes, fontsize=14)
        axes[1, 0].set_title('Load Balance Score')
        
        # Usage ratio
        axes[1, 1].text(0.5, 0.5, f'Usage Ratio:\n{expert_usage_stats.get("top_expert_usage", 0) / max(expert_usage_stats.get("min_expert_usage", 1), 1e-6):.2f}', 
                       ha='center', va='center', transform=axes[1, 1].transAxes, fontsize=14)
        axes[1, 1].set_title('Expert Usage Ratio')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(self.save_dir / save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Expert usage plot saved to {save_path}")
        
        return fig
    
    def plot_confusion_matrix(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> Figure:
        """Plot confusion matrix.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            class_names: Optional class names
            save_path: Optional save path
            
        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(targets, predictions)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        if class_names:
            ax.set_xticklabels(class_names)
            ax.set_yticklabels(class_names)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(self.save_dir / save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> Figure:
        """Plot model comparison results.
        
        Args:
            comparison_df: Model comparison DataFrame
            save_path: Optional save path
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Comparison', fontsize=16)
        
        # Accuracy comparison
        axes[0, 0].bar(range(len(comparison_df)), comparison_df['Test Accuracy'])
        axes[0, 0].set_title('Test Accuracy Comparison')
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(comparison_df)))
        axes[0, 0].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        
        # F1 comparison
        axes[0, 1].bar(range(len(comparison_df)), comparison_df['Test F1'])
        axes[0, 1].set_title('Test F1 Comparison')
        axes[0, 1].set_xlabel('Model')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].set_xticks(range(len(comparison_df)))
        axes[0, 1].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Load balance score comparison
        axes[1, 0].bar(range(len(comparison_df)), comparison_df['Load Balance Score'])
        axes[1, 0].set_title('Load Balance Score Comparison')
        axes[1, 0].set_xlabel('Model')
        axes[1, 0].set_ylabel('Load Balance Score')
        axes[1, 0].set_xticks(range(len(comparison_df)))
        axes[1, 0].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Parameters vs Performance scatter plot
        axes[1, 1].scatter(comparison_df['Parameters'], comparison_df['Test Accuracy'], 
                          s=100, alpha=0.7)
        axes[1, 1].set_title('Parameters vs Performance')
        axes[1, 1].set_xlabel('Number of Parameters')
        axes[1, 1].set_ylabel('Test Accuracy')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add model names as annotations
        for i, row in comparison_df.iterrows():
            axes[1, 1].annotate(row['Model'], 
                               (row['Parameters'], row['Test Accuracy']),
                               xytext=(5, 5), textcoords='offset points',
                               fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(self.save_dir / save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Model comparison plot saved to {save_path}")
        
        return fig
    
    def plot_expert_specialization(
        self,
        model: torch.nn.Module,
        data_loader: torch.utils.data.DataLoader,
        save_path: Optional[str] = None
    ) -> Figure:
        """Plot expert specialization analysis.
        
        Args:
            model: MoE model
            data_loader: Data loader
            save_path: Optional save path
            
        Returns:
            Matplotlib figure
        """
        model.eval()
        
        # Collect expert usage patterns
        expert_usage_by_class = {}
        class_predictions = {}
        
        with torch.no_grad():
            for data, target in data_loader:
                output, aux_outputs = model(data)
                
                expert_indices = aux_outputs['expert_indices']
                expert_weights = aux_outputs['expert_weights']
                
                for i in range(len(target)):
                    class_label = target[i].item()
                    expert_idx = expert_indices[i][0].item()  # Top expert
                    
                    if class_label not in expert_usage_by_class:
                        expert_usage_by_class[class_label] = {}
                    
                    if expert_idx not in expert_usage_by_class[class_label]:
                        expert_usage_by_class[class_label][expert_idx] = 0
                    
                    expert_usage_by_class[class_label][expert_idx] += 1
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create heatmap
        classes = sorted(expert_usage_by_class.keys())
        experts = set()
        for class_data in expert_usage_by_class.values():
            experts.update(class_data.keys())
        experts = sorted(experts)
        
        heatmap_data = np.zeros((len(classes), len(experts)))
        for i, class_label in enumerate(classes):
            for j, expert_idx in enumerate(experts):
                heatmap_data[i, j] = expert_usage_by_class[class_label].get(expert_idx, 0)
        
        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title('Expert Specialization by Class')
        ax.set_xlabel('Expert Index')
        ax.set_ylabel('Class')
        ax.set_xticklabels([f'Expert {i}' for i in experts])
        ax.set_yticklabels([f'Class {i}' for i in classes])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(self.save_dir / save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Expert specialization plot saved to {save_path}")
        
        return fig
    
    def create_summary_report(
        self,
        results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> str:
        """Create a summary report of the analysis.
        
        Args:
            results: Analysis results
            save_path: Optional save path for report
            
        Returns:
            Report text
        """
        report = []
        report.append("="*80)
        report.append("MoE MODEL ANALYSIS REPORT")
        report.append("="*80)
        report.append("")
        
        # Model information
        if 'model_info' in results:
            model_info = results['model_info']
            report.append("MODEL INFORMATION:")
            report.append(f"  Model Class: {model_info.get('class', 'Unknown')}")
            report.append(f"  Parameters: {model_info.get('parameters', 0):,}")
            report.append(f"  Input Dimension: {model_info.get('input_dim', 0)}")
            report.append(f"  Output Dimension: {model_info.get('output_dim', 0)}")
            report.append(f"  Number of Experts: {model_info.get('num_experts', 0)}")
            report.append("")
        
        # Performance metrics
        if 'test_results' in results:
            test_results = results['test_results']
            metrics = test_results.get('metrics', {})
            report.append("PERFORMANCE METRICS:")
            report.append(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
            report.append(f"  F1 Score: {metrics.get('f1', 0):.4f}")
            report.append(f"  Precision: {metrics.get('precision', 0):.4f}")
            report.append(f"  Recall: {metrics.get('recall', 0):.4f}")
            report.append("")
        
        # Expert analysis
        if 'test_results' in results:
            expert_analysis = test_results.get('expert_analysis', {})
            report.append("EXPERT ANALYSIS:")
            report.append(f"  Load Balance Score: {expert_analysis.get('avg_load_balance_score', 0):.4f}")
            report.append(f"  Expert Usage Ratio: {expert_analysis.get('expert_usage_ratio', 1):.2f}")
            report.append(f"  Average Top Expert Usage: {expert_analysis.get('avg_top_expert_usage', 0):.4f}")
            report.append(f"  Average Min Expert Usage: {expert_analysis.get('avg_min_expert_usage', 0):.4f}")
            report.append("")
        
        # Training information
        if 'history' in results:
            history = results['history']
            report.append("TRAINING INFORMATION:")
            report.append(f"  Total Epochs: {history.get('total_epochs', 0)}")
            report.append(f"  Training Time: {history.get('training_time', 0):.2f} seconds")
            report.append(f"  Best Validation Loss: {history.get('best_val_loss', 0):.4f}")
            report.append("")
        
        report.append("="*80)
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(self.save_dir / save_path, 'w') as f:
                f.write(report_text)
            self.logger.info(f"Summary report saved to {save_path}")
        
        return report_text


# Example usage
if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Create sample data
    np.random.seed(42)
    
    # Sample training history
    history = {
        'train_losses': np.random.exponential(0.5, 50).cumsum(),
        'val_losses': np.random.exponential(0.3, 50).cumsum(),
        'train_metrics': [{'accuracy': 0.8 + 0.2 * np.random.random()} for _ in range(50)],
        'val_metrics': [{'accuracy': 0.75 + 0.25 * np.random.random()} for _ in range(50)]
    }
    
    # Sample expert usage stats
    expert_stats = {
        'expert_usage': [0.3, 0.25, 0.2, 0.25],
        'expert_selection_freq': [0.4, 0.3, 0.2, 0.1],
        'load_balance_score': 0.85,
        'top_expert_usage': 0.4,
        'min_expert_usage': 0.1
    }
    
    # Create visualizer
    visualizer = MoEVisualizer()
    
    # Test plotting functions
    visualizer.plot_training_history(history, "training_history.png")
    visualizer.plot_expert_usage(expert_stats, "expert_usage.png")
    
    print("Visualization tests completed!")
