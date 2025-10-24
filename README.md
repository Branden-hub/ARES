# ARES – Adaptive Resonant Solver

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **A modular, self-adapting platform for chat-oriented experimentation across arithmetic resonance, physics modeling, symbolic mathematics, and custom computational pipelines.**

ARES is an intelligent solver framework that combines quantum walk algorithms, spectral analysis, and symbolic computation in an intuitive chat-based interface. Design your experiments through conversation, chain complex workflows, and visualize results--all without external APIs or cloud dependencies.

## ✨ Key Features

### 🧠 **Intelligent Plugin Architecture**

- **Arithmetic Resonance**: Prime-propagated quantum walks with spectral confinement analysis
- **Physics Bridge**: Match experimental data to theoretical models using Wasserstein distance optimization
- **Symbolic Math**: Full SymPy integration for algebraic manipulation and calculus
- **Custom Skills**: Design reusable computational pipelines with JSON specifications

### 🎯 **Adaptive Performance**

- **Smart Resource Management**: Automatic precision scaling based on system resources
- **Compressed Caching**: Intelligent cache with multiple backends (memory, file, Redis)
- **Real-time Monitoring**: Live performance metrics and optimization recommendations
- **Numba Acceleration**: JIT-compiled kernels for compute-intensive operations

### 💬 **Conversational Interface**

- **Streamlit UI**: Interactive parameter tuning with live visualization
- **CLI Tools**: Batch processing, templating, and automation support
- **Progress Streaming**: Real-time updates during long computations
- **Visual Analytics**: Interactive Plotly charts with export capabilities

### 🔧 **Developer-Friendly**

- **Extensible Design**: Plugin system for custom domains and algorithms
- **Configuration Management**: YAML-based configuration with presets and overrides
- **Comprehensive Testing**: Property-based testing with performance benchmarks
- **Type Safety**: Full Pydantic validation and mypy compliance

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Branden-hub/ARES.git
cd ares

# Set up virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Launch the Interactive UI

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` and start experimenting!

### Command Line Usage

**Discover available plugins:**

```bash
python cli.py list --format table
```

**Run a single computation:**

```bash
python cli.py run --plugin arithmetic_resonance \
  --params '{"N": 1009, "Pmax": 97, "steps": 48, "sigma": 0.5, "t": 12.0}'
```

**Batch processing with multiple parameter sets:**

```bash
python cli.py batch --plugin physics_bridge \
  --config experiments/bridge_study.yaml \
  --output-format hdf5 --output results.h5
```

## 📊 Example Workflows

### 1\. Quantum Walk Analysis

Explore spectral properties of prime-based quantum walks:

```python
# Via UI: Select "Arithmetic Resonance" plugin
# Set parameters: N=1009 (prime), Pmax=97, steps=48
# Observe probability evolution and spectral density
```

### 2\. Physics Model Matching

Match experimental time series to theoretical predictions:

```python
# Step 1: Generate target data with Arithmetic Resonance
# Step 2: Use Physics Bridge to find best-fit ring/path model
# Step 3: Compare spectral signatures via interactive plots
```

### 3\. Custom Skill Pipeline

Chain multiple analyses into reusable workflows:

```json
{
  "name": "resonance_to_physics_pipeline",
  "steps": [
    {
      "call": "arith_resonance.run",
      "params": {"N": 1009, "Pmax": 97, "steps": 48, "sigma": 0.5, "t": 12.0}
    },
    {
      "call": "physics_bridge.run",
      "params": {"model": "ring", "N": 1009, "tau_min": 0.01, "tau_max": 3.0},
      "feed": "prev.data.probs -> pasted"
    }
  ]
}
```

### Plugin System

Each plugin implements the base `Plugin` interface:

```python
class Plugin:
    def run(self, user_text: str, params: Dict, memory: Dict) -> Result:
        """Execute plugin logic and return structured results."""

    def ui_params(self, st) -> Dict:
        """Render Streamlit configuration widgets."""

    def health_check(self) -> Dict:
        """Report plugin health and dependencies."""
```

## 📈 Performance

ARES includes comprehensive performance monitoring and optimization:

- **13× faster** arithmetic resonance calculations with Numba JIT compilation
- **Adaptive precision** scaling based on available system resources
- **Compressed caching** reduces storage footprint by ~60%
- **Memory-mapped** loading for large datasets
- **Real-time profiling** with regression detection

See the [performance report](docs/performance_report.md) for detailed benchmarks.

## 🔧 Configuration

ARES uses a hierarchical configuration system supporting:

- **Global defaults** in `config/config.yaml`
- **User overrides** in `~/.ares/config.yaml`
- **Environment variables** with `ARES_*` prefix
- **Runtime updates** via the UI configuration editor

Example configuration:

```yaml
defaults:
  plugin: arithmetic_resonance
  debug: false
  timeout_seconds: 60.0

plugins:
  arithmetic_resonance:
    enabled: true
    cache:
      backend: memory
      ttl: 3600
      max_entries: 32

performance:
  cpu_limit_seconds: 15.0
  memory_limit_mb: 2048
  alert_cpu_ratio: 1.5
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run all tests with coverage
pytest

# Run specific test categories
pytest -m "performance"  # Performance benchmarks
pytest -m "integration"  # Integration tests
pytest -m "property"     # Property-based tests
```

## 📚 Documentation

- **[Getting Started](docs/getting-started.rst)**: Installation and basic usage
- **[Developer Guide](docs/developer-guide.rst)**: Plugin development and contribution guidelines
- **[Performance Report](docs/performance_report.md)**: Benchmarks and optimization details
- **[API Reference](docs/)**: Complete API documentation (generated with Sphinx)

## 🤝 Contributing

We welcome contributions! Please see our [contribution guidelines](.github/CONTRIBUTING.md) for details on:

- Setting up the development environment
- Code style and quality standards
- Testing requirements
- Pull request process

### Development Setup

```bash
# Install Poetry for dependency management
pip install poetry

# Install all dependencies including dev tools
poetry install --with dev,docs

# Set up pre-commit hooks
poetry run pre-commit install

# Run quality checks
poetry run pre-commit run --all-files
```

## 🎯 Use Cases

- **Research**: Quantum walk analysis and spectral graph theory
- **Education**: Interactive exploration of mathematical concepts
- **Prototyping**: Rapid development of computational workflows
- **Analysis**: Time series matching and model validation
- **Automation**: Batch processing of parameter sweeps

## 📄 License

This project is licensed under the MIT License - see the <LICENSE> file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/) for the interactive interface
- Powered by [NumPy](https://numpy.org/) and [Numba](https://numba.pydata.org/) for high-performance computing
- Symbolic mathematics via [SymPy](https://www.sympy.org/)
- Visualization with [Plotly](https://plotly.com/python/)

--------------------------------------------------------------------------------

⭐ **Star this repository if you find ARES useful for your research or projects!**
