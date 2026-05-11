#!/usr/bin/env python3
"""
Comprehensive evaluation and comparison script for MoE models.

This script evaluates different MoE architectures and creates
a leaderboard with detailed analysis.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.data_loader import DataProcessor, create_data_loaders_from_arrays
from models.moe import create_moe_model
from train.trainer import MoETrainer, MoEEvaluator, create_trainer
from utils.utils import set_seed, get_device, create_logger


class MoEComparator:
    """Comparator for different MoE architectures."""
    
    def __init__(self, config: DictConfig) -> None:
        """Initialize comparator.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = create_logger(__name__, level=getattr(logging, config.logging.level))
        self.device = get_device(config.device)
        
        # Results storage
        self.results: List[Dict[str, Any]] = []
        
    def compare_models(
        self,
        model_configs: List[Dict[str, Any]],
        data_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """Compare multiple MoE model configurations.
        
        Args:
            model_configs: List of model configurations
            data_config: Data configuration
            
        Returns:
            DataFrame with comparison results
        """
        self.logger.info(f"Comparing {len(model_configs)} model configurations")
        
        # Load data once
        X_train, X_test, y_train, y_test = hydra.utils.instantiate(data_config)
        
        # Process data
        processor = DataProcessor(task_type=self.config.training.task_type)
        X_train_processed, y_train_processed = processor.fit_transform(X_train, y_train)
        X_test_processed, y_test_processed = processor.transform(X_test, y_test)
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders_from_arrays(
            X_train_processed, X_test_processed, y_train_processed, y_test_processed,
            batch_size=data_config.batch_size,
            val_ratio=data_config.val_ratio,
            random_state=self.config.seed
        )
        
        # Evaluate each model configuration
        for i, model_config in enumerate(model_configs):
            self.logger.info(f"Evaluating model {i+1}/{len(model_configs)}: {model_config['name']}")
            
            try:
                result = self._evaluate_single_model(
                    model_config, train_loader, val_loader, test_loader,
                    X_train_processed.shape[1], len(np.unique(y_train_processed))
                )
                self.results.append(result)
                
            except Exception as e:
                self.logger.error(f"Error evaluating {model_config['name']}: {e}")
                continue
        
        # Create comparison DataFrame
        comparison_df = self._create_comparison_dataframe()
        
        # Save results
        self._save_results(comparison_df)
        
        return comparison_df
    
    def _evaluate_single_model(
        self,
        model_config: Dict[str, Any],
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        input_dim: int,
        output_dim: int
    ) -> Dict[str, Any]:
        """Evaluate a single model configuration."""
        # Set seed for reproducibility
        set_seed(self.config.seed)
        
        # Create model
        model = create_moe_model(
            model_type=model_config['type'],
            input_dim=input_dim,
            output_dim=output_dim,
            **model_config['params']
        )
        
        # Create trainer
        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=self.config.training
        )
        
        # Train model
        history = trainer.train(
            num_epochs=self.config.training.num_epochs,
            early_stopping_patience=self.config.training.early_stopping_patience
        )
        
        # Evaluate on test set
        evaluator = MoEEvaluator(model, device=str(self.device))
        test_results = evaluator.evaluate(test_loader, return_predictions=True)
        
        # Compile results
        result = {
            'model_name': model_config['name'],
            'model_type': model_config['type'],
            'model_params': model_config['params'],
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'training_time': history['training_time'],
            'total_epochs': history['total_epochs'],
            'best_val_loss': history['best_val_loss'],
            'test_metrics': test_results['metrics'],
            'expert_analysis': test_results['expert_analysis'],
            'final_train_loss': history['train_losses'][-1] if history['train_losses'] else 0,
            'final_val_loss': history['val_losses'][-1] if history['val_losses'] else 0
        }
        
        return result
    
    def _create_comparison_dataframe(self) -> pd.DataFrame:
        """Create comparison DataFrame from results."""
        if not self.results:
            return pd.DataFrame()
        
        # Extract key metrics
        comparison_data = []
        for result in self.results:
            row = {
                'Model': result['model_name'],
                'Type': result['model_type'],
                'Parameters': result['num_parameters'],
                'Training Time (s)': result['training_time'],
                'Epochs': result['total_epochs'],
                'Best Val Loss': result['best_val_loss'],
                'Test Accuracy': result['test_metrics'].get('accuracy', 0),
                'Test F1': result['test_metrics'].get('f1', 0),
                'Test Precision': result['test_metrics'].get('precision', 0),
                'Test Recall': result['test_metrics'].get('recall', 0),
                'Load Balance Score': result['expert_analysis'].get('avg_load_balance_score', 0),
                'Expert Usage Ratio': result['expert_analysis'].get('expert_usage_ratio', 1),
            }
            
            # Add model-specific parameters
            params = result['model_params']
            row.update({
                'Num Experts': params.get('num_experts', 0),
                'Expert Hidden Dim': params.get('expert_hidden_dim', 0),
                'Top K': params.get('top_k', 1),
                'Load Balance Weight': params.get('load_balance_weight', 0),
            })
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Sort by test accuracy (descending)
        df = df.sort_values('Test Accuracy', ascending=False).reset_index(drop=True)
        
        return df
    
    def _save_results(self, comparison_df: pd.DataFrame) -> None:
        """Save comparison results."""
        # Save DataFrame
        results_path = Path(self.config.output_dir) / "model_comparison.csv"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(results_path, index=False)
        
        # Save detailed results
        detailed_path = Path(self.config.output_dir) / "detailed_results.yaml"
        OmegaConf.save(OmegaConf.create(self.results), detailed_path)
        
        self.logger.info(f"Results saved to {results_path} and {detailed_path}")
    
    def print_leaderboard(self, comparison_df: pd.DataFrame) -> None:
        """Print formatted leaderboard."""
        if comparison_df.empty:
            self.logger.warning("No results to display")
            return
        
        print("\n" + "="*80)
        print("MoE MODEL COMPARISON LEADERBOARD")
        print("="*80)
        
        # Display top models
        top_models = comparison_df.head(10)
        
        for i, (_, row) in enumerate(top_models.iterrows(), 1):
            print(f"\n{i}. {row['Model']} ({row['Type']})")
            print(f"   Test Accuracy: {row['Test Accuracy']:.4f}")
            print(f"   Test F1: {row['Test F1']:.4f}")
            print(f"   Parameters: {row['Parameters']:,}")
            print(f"   Training Time: {row['Training Time (s)']:.1f}s")
            print(f"   Load Balance Score: {row['Load Balance Score']:.4f}")
            print(f"   Experts: {row['Num Experts']}, Top-K: {row['Top K']}")
        
        print("\n" + "="*80)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main comparison function."""
    # Setup logging
    logger = create_logger(__name__, level=getattr(logging, cfg.logging.level))
    logger.info("Starting MoE model comparison")
    
    # Set random seed
    set_seed(cfg.seed)
    
    # Define model configurations to compare
    model_configs = [
        {
            'name': 'Basic MoE (4 experts, top-2)',
            'type': 'basic',
            'params': {
                'num_experts': 4,
                'expert_hidden_dim': 64,
                'top_k': 2,
                'load_balance_weight': 0.01
            }
        },
        {
            'name': 'Basic MoE (8 experts, top-2)',
            'type': 'basic',
            'params': {
                'num_experts': 8,
                'expert_hidden_dim': 64,
                'top_k': 2,
                'load_balance_weight': 0.01
            }
        },
        {
            'name': 'Switch Transformer MoE',
            'type': 'switch',
            'params': {
                'num_experts': 4,
                'expert_hidden_dim': 64,
                'load_balance_weight': 0.01
            }
        },
        {
            'name': 'GLaM MoE (8 experts)',
            'type': 'glam',
            'params': {
                'num_experts': 8,
                'expert_hidden_dim': 128,
                'top_k': 2,
                'load_balance_weight': 0.01
            }
        },
        {
            'name': 'GLaM MoE (16 experts)',
            'type': 'glam',
            'params': {
                'num_experts': 16,
                'expert_hidden_dim': 128,
                'top_k': 2,
                'load_balance_weight': 0.01
            }
        }
    ]
    
    # Create comparator
    comparator = MoEComparator(cfg)
    
    # Run comparison
    comparison_df = comparator.compare_models(model_configs, cfg.data)
    
    # Print leaderboard
    comparator.print_leaderboard(comparison_df)
    
    logger.info("Model comparison completed!")


if __name__ == "__main__":
    main()
