"""
Interactive Streamlit demo for MoE model exploration.

This demo provides an interactive interface for exploring
different MoE architectures and their behavior.

Author: kryptologyst
GitHub: https://github.com/kryptologyst
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.datasets import load_breast_cancer, make_classification

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.data_loader import DataProcessor, create_data_loaders_from_arrays
from models.moe import create_moe_model
from train.trainer import MoETrainer, MoEEvaluator, create_trainer
from utils.utils import set_seed, get_device
from viz.visualizer import MoEVisualizer


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="MoE Model Explorer",
        page_icon="🧠",
        layout="wide"
    )
    
    st.title("🧠 Mixture of Experts Model Explorer")
    st.markdown("**Author:** kryptologyst | **GitHub:** https://github.com/kryptologyst")
    
    # Safety disclaimer
    st.warning("""
    **⚠️ SAFETY DISCLAIMER**
    
    This is a research and educational demonstration. This model is:
    - NOT for production use
    - NOT for critical decision making
    - NOT for medical, financial, or safety-critical applications
    
    Use at your own risk. Always validate results independently.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Dataset selection
    dataset_option = st.sidebar.selectbox(
        "Select Dataset",
        ["Breast Cancer", "Synthetic Classification", "Custom Upload"]
    )
    
    # Model configuration
    st.sidebar.subheader("Model Configuration")
    model_type = st.sidebar.selectbox(
        "MoE Architecture",
        ["Basic MoE", "Switch Transformer", "GLaM MoE"]
    )
    
    num_experts = st.sidebar.slider("Number of Experts", 2, 16, 4)
    expert_hidden_dim = st.sidebar.slider("Expert Hidden Dimension", 32, 256, 64)
    top_k = st.sidebar.slider("Top-K Experts", 1, min(4, num_experts), 2)
    load_balance_weight = st.sidebar.slider("Load Balance Weight", 0.0, 0.1, 0.01)
    
    # Training configuration
    st.sidebar.subheader("Training Configuration")
    num_epochs = st.sidebar.slider("Number of Epochs", 10, 200, 50)
    learning_rate = st.sidebar.slider("Learning Rate", 1e-5, 1e-2, 1e-3, format="%.0e")
    batch_size = st.sidebar.slider("Batch Size", 16, 128, 32)
    
    # Load data
    if dataset_option == "Breast Cancer":
        data = load_breast_cancer()
        X, y = data.data, data.target
        dataset_name = "breast_cancer"
    elif dataset_option == "Synthetic Classification":
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_classes=2,
            random_state=42
        )
        dataset_name = "synthetic"
    else:
        st.error("Custom upload not implemented yet")
        return
    
    # Process data
    processor = DataProcessor(task_type="classification")
    X_processed, y_processed = processor.fit_transform(X, y)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders_from_arrays(
        X_processed, X_processed, y_processed, y_processed,
        batch_size=batch_size,
        val_ratio=0.2,
        random_state=42
    )
    
    # Display dataset info
    st.subheader("Dataset Information")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Samples", len(X))
    with col2:
        st.metric("Features", X.shape[1])
    with col3:
        st.metric("Classes", len(np.unique(y)))
    with col4:
        st.metric("Task Type", "Classification")
    
    # Train model
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            # Set seed
            set_seed(42)
            
            # Create model
            model_type_map = {
                "Basic MoE": "basic",
                "Switch Transformer": "switch",
                "GLaM MoE": "glam"
            }
            
            model = create_moe_model(
                model_type=model_type_map[model_type],
                input_dim=X_processed.shape[1],
                output_dim=len(np.unique(y_processed)),
                num_experts=num_experts,
                expert_hidden_dim=expert_hidden_dim,
                top_k=top_k,
                load_balance_weight=load_balance_weight
            )
            
            # Create trainer
            trainer = create_trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config={
                    'learning_rate': learning_rate,
                    'num_epochs': num_epochs,
                    'task_type': 'classification',
                    'device': 'auto',
                    'save_dir': 'checkpoints',
                    'log_interval': 10
                }
            )
            
            # Train
            history = trainer.train(num_epochs=num_epochs, early_stopping_patience=10)
            
            # Evaluate
            evaluator = MoEEvaluator(model, device="auto")
            test_results = evaluator.evaluate(test_loader, return_predictions=True)
            
            # Store results in session state
            st.session_state['model'] = model
            st.session_state['history'] = history
            st.session_state['test_results'] = test_results
            st.session_state['trainer'] = trainer
    
    # Display results if model is trained
    if 'model' in st.session_state:
        st.subheader("Training Results")
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        metrics = st.session_state['test_results']['metrics']
        
        with col1:
            st.metric("Test Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        with col2:
            st.metric("Test F1", f"{metrics.get('f1', 0):.4f}")
        with col3:
            st.metric("Test Precision", f"{metrics.get('precision', 0):.4f}")
        with col4:
            st.metric("Test Recall", f"{metrics.get('recall', 0):.4f}")
        
        # Expert analysis
        st.subheader("Expert Analysis")
        expert_analysis = st.session_state['test_results']['expert_analysis']
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Load Balance Score", f"{expert_analysis.get('avg_load_balance_score', 0):.4f}")
        with col2:
            st.metric("Expert Usage Ratio", f"{expert_analysis.get('expert_usage_ratio', 1):.2f}")
        with col3:
            st.metric("Top Expert Usage", f"{expert_analysis.get('avg_top_expert_usage', 0):.4f}")
        with col4:
            st.metric("Min Expert Usage", f"{expert_analysis.get('avg_min_expert_usage', 0):.4f}")
        
        # Visualizations
        st.subheader("Visualizations")
        
        # Create visualizer
        visualizer = MoEVisualizer()
        
        # Training history plot
        st.subheader("Training History")
        fig_history = visualizer.plot_training_history(st.session_state['history'])
        st.pyplot(fig_history)
        
        # Expert usage plot
        st.subheader("Expert Usage Analysis")
        
        # Get expert usage stats from model
        model = st.session_state['model']
        model.eval()
        
        with torch.no_grad():
            sample_data = next(iter(test_loader))[0][:100]  # Sample 100 points
            expert_stats = model.get_expert_usage_stats(sample_data)
        
        fig_expert = visualizer.plot_expert_usage(expert_stats)
        st.pyplot(fig_expert)
        
        # Model information
        st.subheader("Model Information")
        
        param_count = sum(p.numel() for p in model.parameters())
        model_info = {
            'Model Type': model_type,
            'Number of Experts': num_experts,
            'Expert Hidden Dimension': expert_hidden_dim,
            'Top-K': top_k,
            'Total Parameters': f"{param_count:,}",
            'Load Balance Weight': load_balance_weight
        }
        
        for key, value in model_info.items():
            st.text(f"{key}: {value}")
        
        # Download results
        st.subheader("Download Results")
        
        # Create results summary
        results_summary = {
            'model_config': model_info,
            'performance_metrics': metrics,
            'expert_analysis': expert_analysis,
            'training_history': {
                'total_epochs': st.session_state['history']['total_epochs'],
                'training_time': st.session_state['history']['training_time'],
                'best_val_loss': st.session_state['history']['best_val_loss']
            }
        }
        
        # Convert to DataFrame for download
        results_df = pd.DataFrame([
            {'Metric': k, 'Value': v} for k, v in metrics.items()
        ])
        
        st.download_button(
            label="📊 Download Results CSV",
            data=results_df.to_csv(index=False),
            file_name="moe_results.csv",
            mime="text/csv"
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **About this Demo:**
    
    This interactive demo showcases different Mixture of Experts (MoE) architectures:
    - **Basic MoE**: Standard MoE with configurable top-k expert selection
    - **Switch Transformer**: Single expert selection with load balancing
    - **GLaM MoE**: Large-scale MoE with top-k selection and GELU activation
    
    The demo allows you to experiment with different configurations and observe how
    they affect model performance and expert usage patterns.
    
    **Key Features:**
    - Interactive model configuration
    - Real-time training visualization
    - Expert usage analysis
    - Performance metrics comparison
    - Results download
    
    **Educational Value:**
    - Understanding MoE architectures
    - Exploring expert specialization
    - Analyzing load balancing effects
    - Comparing different routing strategies
    """)
    
    st.markdown("**Author:** kryptologyst | **GitHub:** https://github.com/kryptologyst")


if __name__ == "__main__":
    main()
