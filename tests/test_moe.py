"""
Unit tests for MoE models.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import pytest
import torch
import numpy as np
from src.models.moe import (
    Expert, GatingNetwork, MixtureOfExperts, 
    SwitchTransformerMoE, GLaMMoE, create_moe_model
)
from src.utils.utils import set_seed, get_device, count_parameters
from src.data.data_loader import SimpleDataset, DataProcessor


class TestExpert:
    """Test Expert network."""
    
    def test_expert_creation(self):
        """Test expert network creation."""
        expert = Expert(10, 64, 2)
        assert expert.input_dim == 10
        assert expert.hidden_dim == 64
        assert expert.output_dim == 2
    
    def test_expert_forward(self):
        """Test expert forward pass."""
        expert = Expert(10, 64, 2)
        x = torch.randn(5, 10)
        output = expert(x)
        assert output.shape == (5, 2)
    
    def test_expert_activations(self):
        """Test different activation functions."""
        activations = ["relu", "gelu", "swish"]
        for activation in activations:
            expert = Expert(10, 64, 2, activation=activation)
            x = torch.randn(5, 10)
            output = expert(x)
            assert output.shape == (5, 2)


class TestGatingNetwork:
    """Test Gating Network."""
    
    def test_gating_creation(self):
        """Test gating network creation."""
        gate = GatingNetwork(10, 4, top_k=2)
        assert gate.num_experts == 4
        assert gate.top_k == 2
    
    def test_gating_forward(self):
        """Test gating network forward pass."""
        gate = GatingNetwork(10, 4, top_k=2)
        x = torch.randn(5, 10)
        gate_output, expert_indices, expert_weights = gate(x)
        
        assert gate_output.shape == (5, 4)
        assert expert_indices.shape == (5, 2)
        assert expert_weights.shape == (5, 2)
        assert torch.allclose(expert_weights.sum(dim=1), torch.ones(5))
    
    def test_load_balancing_loss(self):
        """Test load balancing loss computation."""
        gate = GatingNetwork(10, 4, top_k=2)
        x = torch.randn(100, 10)
        gate_output, _, _ = gate(x)
        loss = gate.load_balancing_loss(gate_output)
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0


class TestMixtureOfExperts:
    """Test Mixture of Experts model."""
    
    def test_moe_creation(self):
        """Test MoE model creation."""
        moe = MixtureOfExperts(10, 2, num_experts=4)
        assert moe.num_experts == 4
        assert len(moe.experts) == 4
    
    def test_moe_forward(self):
        """Test MoE forward pass."""
        moe = MixtureOfExperts(10, 2, num_experts=4, top_k=2)
        x = torch.randn(5, 10)
        output, aux_outputs = moe(x)
        
        assert output.shape == (5, 2)
        assert 'gate_output' in aux_outputs
        assert 'expert_indices' in aux_outputs
        assert 'expert_weights' in aux_outputs
        assert 'load_balance_loss' in aux_outputs
    
    def test_expert_usage_stats(self):
        """Test expert usage statistics."""
        moe = MixtureOfExperts(10, 2, num_experts=4)
        x = torch.randn(100, 10)
        stats = moe.get_expert_usage_stats(x)
        
        assert 'expert_usage' in stats
        assert 'expert_selection_freq' in stats
        assert 'load_balance_score' in stats
        assert len(stats['expert_usage']) == 4


class TestMoEVariants:
    """Test different MoE variants."""
    
    def test_switch_transformer_moe(self):
        """Test Switch Transformer MoE."""
        switch_moe = SwitchTransformerMoE(10, 2, num_experts=4)
        x = torch.randn(5, 10)
        output, aux_outputs = switch_moe(x)
        
        assert output.shape == (5, 2)
        assert aux_outputs['expert_indices'].shape[1] == 1  # top_k=1
    
    def test_glam_moe(self):
        """Test GLaM MoE."""
        glam_moe = GLaMMoE(10, 2, num_experts=8, top_k=2)
        x = torch.randn(5, 10)
        output, aux_outputs = glam_moe(x)
        
        assert output.shape == (5, 2)
        assert aux_outputs['expert_indices'].shape[1] == 2  # top_k=2
    
    def test_create_moe_model_factory(self):
        """Test MoE model factory function."""
        model_types = ["basic", "switch", "glam"]
        
        for model_type in model_types:
            model = create_moe_model(model_type, 10, 2)
            assert isinstance(model, (MixtureOfExperts, SwitchTransformerMoE, GLaMMoE))
            
            x = torch.randn(5, 10)
            output, aux_outputs = model(x)
            assert output.shape == (5, 2)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        # This is hard to test directly, but we can check it doesn't raise errors
        assert True
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = MixtureOfExperts(10, 2, num_experts=4)
        counts = count_parameters(model)
        
        assert 'total' in counts
        assert 'trainable' in counts
        assert 'non_trainable' in counts
        assert counts['total'] > 0


class TestDataLoader:
    """Test data loading utilities."""
    
    def test_simple_dataset(self):
        """Test SimpleDataset."""
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        dataset = SimpleDataset(X, y)
        assert len(dataset) == 100
        
        x_sample, y_sample = dataset[0]
        assert x_sample.shape == (10,)
        assert isinstance(y_sample, torch.Tensor)
    
    def test_data_processor(self):
        """Test DataProcessor."""
        processor = DataProcessor(task_type="classification")
        
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 3, 100)
        
        X_processed, y_processed = processor.fit_transform(X, y)
        
        assert X_processed.shape == X.shape
        assert y_processed.shape == y.shape
        assert processor.is_fitted


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training."""
        # Create model
        model = MixtureOfExperts(10, 2, num_experts=4, top_k=2)
        
        # Create dummy data
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        
        # Create data loaders
        from torch.utils.data import DataLoader, TensorDataset
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        # Create trainer
        from src.train.trainer import create_trainer
        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config={
                'learning_rate': 0.001,
                'num_epochs': 2,  # Short training for test
                'task_type': 'classification',
                'device': 'cpu',
                'save_dir': 'test_checkpoints',
                'log_interval': 10
            }
        )
        
        # Train for a few epochs
        history = trainer.train(num_epochs=2, early_stopping_patience=10)
        
        assert len(history['train_losses']) == 2
        assert len(history['val_losses']) == 2
        assert history['total_epochs'] == 2


if __name__ == "__main__":
    pytest.main([__file__])
