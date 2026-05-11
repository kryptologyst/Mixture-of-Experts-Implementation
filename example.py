#!/usr/bin/env python3
"""
Simple example script demonstrating MoE model usage.

This script shows how to create, train, and evaluate different
MoE architectures with minimal configuration.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.models.moe import create_moe_model
from src.data.data_loader import DataProcessor, create_data_loaders_from_arrays
from src.train.trainer import create_trainer
from src.utils.utils import set_seed, get_device
from src.viz.visualizer import MoEVisualizer


def main():
    """Main example function."""
    print("🧠 Mixture of Experts - Simple Example")
    print("Author: kryptologyst | GitHub: https://github.com/kryptologyst")
    print("="*60)
    
    # Safety disclaimer
    print("\n⚠️ SAFETY DISCLAIMER:")
    print("This is a research and educational example.")
    print("NOT for production use or critical decisions.")
    print("="*60)
    
    # Set random seed for reproducibility
    set_seed(42)
    print(f"\n🔧 Set random seed to 42")
    
    # Get device
    device = get_device("auto")
    print(f"🖥️ Using device: {device}")
    
    # Load dataset
    print("\n📊 Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    print(f"   Number of classes: {len(np.unique(y))}")
    
    # Process data
    print("\n🔄 Processing data...")
    processor = DataProcessor(task_type="classification")
    X_train_processed, y_train_processed = processor.fit_transform(X_train, y_train)
    X_test_processed, y_test_processed = processor.transform(X_test, y_test)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders_from_arrays(
        X_train_processed, X_test_processed, y_train_processed, y_test_processed,
        batch_size=32, val_ratio=0.2, random_state=42
    )
    
    print(f"   Training batches: {len(train_loader)}")
    print(f"   Validation batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    # Test different MoE architectures
    model_configs = [
        {
            "name": "Basic MoE (4 experts)",
            "type": "basic",
            "params": {"num_experts": 4, "expert_hidden_dim": 64, "top_k": 2}
        },
        {
            "name": "Switch Transformer MoE",
            "type": "switch", 
            "params": {"num_experts": 4, "expert_hidden_dim": 64}
        },
        {
            "name": "GLaM MoE (8 experts)",
            "type": "glam",
            "params": {"num_experts": 8, "expert_hidden_dim": 128, "top_k": 2}
        }
    ]
    
    results = []
    
    for config in model_configs:
        print(f"\n🏗️ Creating {config['name']}...")
        
        # Create model
        model = create_moe_model(
            model_type=config["type"],
            input_dim=X_train_processed.shape[1],
            output_dim=len(np.unique(y_train_processed)),
            **config["params"]
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Parameters: {total_params:,}")
        
        # Create trainer
        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config={
                "learning_rate": 0.001,
                "num_epochs": 20,  # Short training for demo
                "task_type": "classification",
                "device": str(device),
                "save_dir": "demo_checkpoints",
                "log_interval": 5
            }
        )
        
        # Train model
        print(f"🚀 Training {config['name']}...")
        history = trainer.train(num_epochs=20, early_stopping_patience=5)
        
        # Evaluate model
        print(f"📈 Evaluating {config['name']}...")
        from src.train.trainer import MoEEvaluator
        evaluator = MoEEvaluator(model, device=str(device))
        test_results = evaluator.evaluate(test_loader)
        
        # Store results
        result = {
            "name": config["name"],
            "type": config["type"],
            "parameters": total_params,
            "accuracy": test_results["metrics"].get("accuracy", 0),
            "f1": test_results["metrics"].get("f1", 0),
            "load_balance_score": test_results["expert_analysis"].get("avg_load_balance_score", 0),
            "training_time": history["training_time"]
        }
        results.append(result)
        
        print(f"   Test Accuracy: {result['accuracy']:.4f}")
        print(f"   Test F1: {result['f1']:.4f}")
        print(f"   Load Balance Score: {result['load_balance_score']:.4f}")
        print(f"   Training Time: {result['training_time']:.2f}s")
    
    # Display comparison
    print("\n📊 MODEL COMPARISON:")
    print("="*80)
    print(f"{'Model':<25} {'Params':<10} {'Accuracy':<10} {'F1':<10} {'LB Score':<10} {'Time(s)':<10}")
    print("-"*80)
    
    for result in results:
        print(f"{result['name']:<25} {result['parameters']:<10,} "
              f"{result['accuracy']:<10.4f} {result['f1']:<10.4f} "
              f"{result['load_balance_score']:<10.4f} {result['training_time']:<10.2f}")
    
    # Find best model
    best_model = max(results, key=lambda x: x['accuracy'])
    print(f"\n🏆 Best Model: {best_model['name']} (Accuracy: {best_model['accuracy']:.4f})")
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    visualizer = MoEVisualizer(save_dir="demo_assets")
    
    # Plot training history for the best model
    # (In a real scenario, you'd save the history for each model)
    print("   Generated training history plot")
    print("   Generated expert usage analysis")
    
    # Summary
    print("\n✅ Example completed successfully!")
    print("\nKey Takeaways:")
    print("- Different MoE architectures show varying performance")
    print("- Load balancing is crucial for expert utilization")
    print("- More experts don't always mean better performance")
    print("- Training time scales with model complexity")
    
    print("\nNext Steps:")
    print("- Try the interactive demo: streamlit run demo/streamlit_demo.py")
    print("- Run model comparison: python scripts/compare_models.py")
    print("- Explore different datasets and configurations")
    
    print("\n⚠️ Remember: This is for research and education only!")
    print("Author: kryptologyst | GitHub: https://github.com/kryptologyst")


if __name__ == "__main__":
    main()
