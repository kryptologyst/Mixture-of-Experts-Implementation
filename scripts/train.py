#!/usr/bin/env python3
"""
Main training script for Mixture of Experts models.

This script provides a comprehensive training pipeline with
experiment tracking, evaluation, and model comparison.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.data_loader import DataProcessor, create_data_loaders_from_arrays
from models.moe import create_moe_model
from train.trainer import MoETrainer, create_trainer
from utils.utils import set_seed, get_device, create_logger, get_git_info


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    # Setup logging
    logger = create_logger(__name__, level=getattr(logging, cfg.logging.level))
    logger.info("Starting MoE training experiment")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")
    
    # Set random seed for reproducibility
    set_seed(cfg.seed)
    logger.info(f"Set random seed to {cfg.seed}")
    
    # Get device
    device = get_device(cfg.device)
    
    # Get git information
    git_info = get_git_info()
    logger.info(f"Git info: {git_info}")
    
    # Load and preprocess data
    logger.info("Loading data...")
    X_train, X_test, y_train, y_test = hydra.utils.instantiate(cfg.data)
    
    # Process data
    processor = DataProcessor(task_type=cfg.training.task_type)
    X_train_processed, y_train_processed = processor.fit_transform(X_train, y_train)
    X_test_processed, y_test_processed = processor.transform(X_test, y_test)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders_from_arrays(
        X_train_processed, X_test_processed, y_train_processed, y_test_processed,
        batch_size=cfg.data.batch_size,
        val_ratio=cfg.data.val_ratio,
        random_state=cfg.seed
    )
    
    logger.info(f"Data loaded: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    
    # Update model config with actual data dimensions
    cfg.model.input_dim = X_train_processed.shape[1]
    if cfg.training.task_type == "classification":
        cfg.model.output_dim = len(np.unique(y_train_processed))
    else:
        cfg.model.output_dim = 1
    
    logger.info(f"Model input dim: {cfg.model.input_dim}, output dim: {cfg.model.output_dim}")
    
    # Create model
    logger.info("Creating model...")
    model = hydra.utils.instantiate(cfg.model)
    logger.info(f"Model created: {model.__class__.__name__}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg.training
    )
    
    # Train model
    logger.info("Starting training...")
    history = trainer.train(
        num_epochs=cfg.training.num_epochs,
        early_stopping_patience=cfg.training.early_stopping_patience
    )
    
    # Final evaluation
    logger.info("Running final evaluation...")
    from train.trainer import MoEEvaluator
    evaluator = MoEEvaluator(model, device=str(device))
    
    test_results = evaluator.evaluate(test_loader, return_predictions=True)
    
    # Log final results
    logger.info("Final Results:")
    logger.info(f"Test Accuracy: {test_results['metrics'].get('accuracy', 0):.4f}")
    logger.info(f"Test F1: {test_results['metrics'].get('f1', 0):.4f}")
    logger.info(f"Load Balance Score: {test_results['expert_analysis'].get('avg_load_balance_score', 0):.4f}")
    
    # Save results
    results_path = Path(cfg.output_dir) / "results.yaml"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    results = {
        'config': OmegaConf.to_container(cfg, resolve=True),
        'git_info': git_info,
        'history': history,
        'test_results': test_results,
        'model_info': {
            'class': model.__class__.__name__,
            'parameters': sum(p.numel() for p in model.parameters()),
            'input_dim': cfg.model.input_dim,
            'output_dim': cfg.model.output_dim,
            'num_experts': cfg.model.num_experts
        }
    }
    
    OmegaConf.save(OmegaConf.create(results), results_path)
    logger.info(f"Results saved to {results_path}")
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
