# Interpretability Learning Path

A hands-on introduction to neural network interpretability from first principles.

## Quick Start

```bash
cd learning/interpretability
python simple_network.py      # Start here - basic network and weights
python activation_analysis.py # What neurons detect
python circuit_analysis.py    # How neurons work together  
python advanced_techniques.py # Modern interpretability methods
```

## Learning Progression

### 1. Simple Network (`simple_network.py`)
- Train a tiny 2-input, 4-hidden, 1-output network on XOR
- **Key concepts**: Weight inspection, decision boundaries
- **Output**: Training loss plot, decision boundary visualization

### 2. Activation Analysis (`activation_analysis.py`) 
- Analyze what each neuron responds to
- **Key concepts**: Activation patterns, neuron specialization
- **Output**: Neuron activation heatmaps, behavior analysis

### 3. Circuit Analysis (`circuit_analysis.py`)
- Understand how neurons collaborate
- **Key concepts**: Information flow, ablation studies, activation patching
- **Output**: Correlation matrices, ablation results

### 4. Advanced Techniques (`advanced_techniques.py`)
- Modern interpretability methods
- **Key concepts**: Integrated gradients, feature visualization, probing
- **Output**: Attribution maps, optimal inputs, concept analysis

## Key Interpretability Concepts Covered

- **Mechanistic Interpretability**: Reverse-engineering neural computations
- **Circuits**: Groups of neurons implementing specific algorithms  
- **Features**: What individual neurons detect/represent
- **Superposition**: Multiple features encoded in single neurons
- **Activation Patching**: Causal intervention techniques
- **Probing**: Testing what information is linearly accessible

## Files Generated

- `simple_network_results.png` - Training curves and decision boundary
- `neuron_analysis.png` - Individual neuron activation patterns
- `neuron_correlations.png` - How neurons relate to each other
- `neuron_decomposition.png` - Each neuron's contribution
- `representation_analysis.png` - Hidden space structure
- `attention_analysis.png` - Feature importance patterns

## Next Steps

1. **Scale up**: Apply these techniques to larger networks (transformers, CNNs)
2. **Real tasks**: Try on language models, vision models
3. **Tool familiarity**: Learn TransformerLens, Captum, other interpretability libraries
4. **Research**: Read papers on mechanistic interpretability, circuits research

## Key Papers to Read Next

- "Zoom In: An Introduction to Circuits" (Olah et al.)
- "A Mathematical Framework for Transformer Circuits" (Elhage et al.)  
- "Toy Models of Superposition" (Elhage et al.)
- "Progress measures for grokking via mechanistic interpretability" (Nanda et al.)

This foundation gives you the core intuitions for understanding how neural networks work internally - the essence of interpretability research!