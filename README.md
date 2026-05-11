# Mixture of Experts Implementation

A comprehensive, modern implementation of Mixture of Experts (MoE) models for research and education, featuring multiple architectures, advanced routing mechanisms, and interactive demos.

**Author:** kryptologyst  
**GitHub:** https://github.com/kryptologyst

## ⚠️ SAFETY DISCLAIMER

**This implementation is for research and educational purposes only.**

- **NOT for production use**
- **NOT for critical decision making**  
- **NOT for medical, financial, or safety-critical applications**
- **NOT for production decisions/control**

Use at your own risk. Always validate results independently and consult domain experts for real-world applications.

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Mixture-of-Experts-Implementation.git
cd Mixture-of-Experts-Implementation

# Install dependencies
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Basic Usage

```python
import torch
from src.models.moe import create_moe_model

# Create a basic MoE model
model = create_moe_model(
    model_type="basic",
    input_dim=30,
    output_dim=2,
    num_experts=4,
    expert_hidden_dim=64,
    top_k=2
)

# Train the model
# ... (see examples below)
```

### Interactive Demo

```bash
# Launch the Streamlit demo
streamlit run demo/streamlit_demo.py
```

## Architecture Overview

This implementation provides three main MoE architectures:

### 1. Basic MoE
- Configurable top-k expert selection
- Load balancing with KL divergence loss
- Support for different activation functions
- Expert dropout for regularization

### 2. Switch Transformer MoE
- Single expert selection (top_k=1)
- Optimized for efficiency
- Load balancing mechanisms
- Based on the Switch Transformer paper

### 3. GLaM MoE
- Top-k expert selection (typically k=2)
- Larger expert networks
- GELU activation
- Inspired by the GLaM architecture

## Features

### Core Features
- **Multiple MoE Architectures**: Basic, Switch Transformer, and GLaM-style MoE
- **Advanced Routing**: Top-k expert selection with load balancing
- **Comprehensive Evaluation**: Classification and regression metrics
- **Expert Analysis**: Usage patterns, specialization, and load balancing
- **Interactive Demos**: Streamlit interface for exploration
- **Reproducible**: Deterministic seeding and configuration management

### Technical Features
- **Modern PyTorch**: Built with PyTorch 2.x and modern practices
- **Type Hints**: Full type annotations for better code quality
- **Configuration Management**: Hydra-based configuration system
- **Experiment Tracking**: Built-in logging and result saving
- **Device Support**: Automatic CUDA/MPS/CPU detection
- **Data Processing**: Comprehensive data loading and preprocessing

## Usage Examples

### Training a Model

```python
from scripts.train import main
import hydra
from omegaconf import DictConfig

# Train with default configuration
python scripts/train.py

# Train with custom configuration
python scripts/train.py model=switch_moe data=synthetic training.num_epochs=100
```

### Model Comparison

```python
# Compare different MoE architectures
python scripts/compare_models.py
```

### Interactive Demo

```bash
# Launch the Streamlit demo
streamlit run demo/streamlit_demo.py
```

## Project Structure

```
mixture-of-experts/
├── src/
│   ├── models/
│   │   └── moe.py              # MoE model implementations
│   ├── data/
│   │   └── data_loader.py      # Data loading and preprocessing
│   ├── train/
│   │   └── trainer.py          # Training framework
│   ├── metrics/
│   │   └── metrics.py          # Evaluation metrics
│   ├── utils/
│   │   └── utils.py            # Utility functions
│   └── viz/
│       └── visualizer.py       # Visualization tools
├── configs/
│   ├── config.yaml             # Main configuration
│   ├── model/                  # Model configurations
│   ├── data/                   # Data configurations
│   └── training/               # Training configurations
├── scripts/
│   ├── train.py                # Training script
│   └── compare_models.py       # Model comparison script
├── demo/
│   └── streamlit_demo.py       # Interactive demo
├── tests/                      # Unit tests
├── assets/                     # Generated plots and results
└── README.md                   # This file
```

## Configuration

The project uses Hydra for configuration management. Key configuration files:

- `configs/config.yaml`: Main configuration
- `configs/model/`: Model architecture configurations
- `configs/data/`: Dataset configurations
- `configs/training/`: Training configurations

### Example Configuration

```yaml
# Model configuration
model:
  _target_: src.models.moe.MixtureOfExperts
  input_dim: 30
  output_dim: 2
  num_experts: 4
  expert_hidden_dim: 64
  top_k: 2
  load_balance_weight: 0.01

# Training configuration
training:
  num_epochs: 100
  learning_rate: 0.001
  batch_size: 32
```

## Evaluation Metrics

### Classification Metrics
- Accuracy, Precision, Recall, F1-Score
- AUC-ROC, AUC-PR
- Confusion Matrix

### Regression Metrics
- MSE, RMSE, MAE
- R² Score
- MAPE, SMAPE

### MoE-Specific Metrics
- Load Balance Score
- Expert Usage Entropy
- Expert Utilization Ratio
- Expert Specialization Analysis

## Datasets

### Built-in Datasets
- **Breast Cancer**: Binary classification (30 features)
- **Digits**: Multi-class classification (64 features)
- **Wine**: Multi-class classification (13 features)
- **Iris**: Multi-class classification (4 features)
- **Synthetic**: Configurable synthetic datasets

### Custom Datasets
Support for CSV files and custom data loaders.

## Research Applications

This implementation is suitable for:

- **MoE Architecture Research**: Comparing different routing strategies
- **Load Balancing Studies**: Analyzing expert usage patterns
- **Scalability Analysis**: Understanding MoE behavior at different scales
- **Educational Purposes**: Learning MoE concepts and implementations

## Experiments

### Model Comparison
Run comprehensive comparisons between different MoE architectures:

```bash
python scripts/compare_models.py
```

This will:
- Train multiple MoE variants
- Compare performance metrics
- Analyze expert usage patterns
- Generate comparison visualizations
- Create a leaderboard

### Ablation Studies
The configuration system allows easy ablation studies:

```bash
# Compare different numbers of experts
python scripts/train.py model.num_experts=4
python scripts/train.py model.num_experts=8
python scripts/train.py model.num_experts=16

# Compare different top-k values
python scripts/train.py model.top_k=1
python scripts/train.py model.top_k=2
python scripts/train.py model.top_k=4
```

## Visualization

The project includes comprehensive visualization tools:

- **Training History**: Loss curves, accuracy plots
- **Expert Usage**: Usage patterns, load balancing
- **Model Comparison**: Performance comparisons
- **Confusion Matrices**: Classification results
- **Expert Specialization**: Class-expert relationships

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_moe.py -v
```

## Development

### Code Quality
- **Black**: Code formatting
- **Ruff**: Linting
- **MyPy**: Type checking
- **Pre-commit**: Git hooks

### Setup Development Environment

```bash
# Install development dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run code quality checks
black src/
ruff check src/
mypy src/
```

## References

- **Switch Transformer**: [Fedus et al., 2022](https://arxiv.org/abs/2101.03961)
- **GLaM**: [Du et al., 2022](https://arxiv.org/abs/2112.06905)
- **Mixture of Experts**: [Shazeer et al., 2017](https://arxiv.org/abs/1701.06538)

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the excellent framework
- Hugging Face for transformers library
- The MoE research community
- Contributors and users

## Contact

**Author:** kryptologyst  
**GitHub:** https://github.com/kryptologyst

For questions, issues, or contributions, please use GitHub issues.

---

**Remember:** This is a research and educational implementation. Always validate results independently and consult domain experts for real-world applications.
# Mixture-of-Experts-Implementation
