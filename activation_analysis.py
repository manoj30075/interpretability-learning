"""
Activation Analysis - Understanding What Neurons Do
This script analyzes the activations of our trained network to understand
what each neuron has learned to detect.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from simple_network import SimpleNetwork, generate_data, train_network

def get_activations(model, X):
    """Extract activations from each layer"""
    activations = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hooks
    model.layer1.register_forward_hook(hook_fn('layer1_output'))
    model.activation.register_forward_hook(hook_fn('activation_output'))
    
    # Forward pass
    with torch.no_grad():
        output = model(X)
    
    return activations, output

def analyze_neuron_behavior(model, X, y):
    """Analyze what each hidden neuron responds to"""
    activations, _ = get_activations(model, X)
    hidden_activations = activations['activation_output']  # After ReLU
    
    print("=== NEURON ANALYSIS ===")
    print(f"Hidden layer has {hidden_activations.shape[1]} neurons")
    
    # Analyze each neuron
    for neuron_idx in range(hidden_activations.shape[1]):
        neuron_output = hidden_activations[:, neuron_idx]
        
        # Find when this neuron is most active
        top_activations = torch.topk(neuron_output, k=10)
        activation_threshold = neuron_output.mean() + neuron_output.std()
        highly_active = neuron_output > activation_threshold
        
        print(f"\nNeuron {neuron_idx}:")
        print(f"  Max activation: {neuron_output.max():.3f}")
        print(f"  Mean activation: {neuron_output.mean():.3f}")
        print(f"  Active on {highly_active.sum()} / {len(neuron_output)} samples")
        
        # Analyze what inputs make this neuron fire
        if highly_active.sum() > 0:
            active_inputs = X[highly_active]
            active_labels = y[highly_active]
            
            print(f"  When active - Class 0: {(active_labels == 0).sum()}, Class 1: {(active_labels == 1).sum()}")
            print(f"  Mean input when active: [{active_inputs[:, 0].mean():.3f}, {active_inputs[:, 1].mean():.3f}]")

def visualize_neuron_activations(model, X, y):
    """Create visualizations of what each neuron detects"""
    activations, _ = get_activations(model, X)
    hidden_activations = activations['activation_output']
    
    n_neurons = hidden_activations.shape[1]
    fig, axes = plt.subplots(2, n_neurons, figsize=(4*n_neurons, 8))
    
    if n_neurons == 1:
        axes = axes.reshape(2, 1)
    
    for neuron_idx in range(n_neurons):
        neuron_output = hidden_activations[:, neuron_idx].numpy()
        X_np = X.numpy()
        y_np = y.numpy().flatten()
        
        # Top plot: Activation strength as color
        ax1 = axes[0, neuron_idx]
        scatter = ax1.scatter(X_np[:, 0], X_np[:, 1], c=neuron_output, 
                            cmap='viridis', alpha=0.7, s=20)
        ax1.set_title(f'Neuron {neuron_idx} Activations')
        ax1.set_xlabel('Feature 1')
        ax1.set_ylabel('Feature 2')
        plt.colorbar(scatter, ax=ax1, label='Activation')
        
        # Bottom plot: High vs low activation regions
        ax2 = axes[1, neuron_idx]
        threshold = neuron_output.mean() + neuron_output.std()
        high_activation = neuron_output > threshold
        
        ax2.scatter(X_np[high_activation, 0], X_np[high_activation, 1], 
                   c='red', label='High Activation', alpha=0.7, s=30)
        ax2.scatter(X_np[~high_activation, 0], X_np[~high_activation, 1], 
                   c='lightblue', label='Low Activation', alpha=0.5, s=20)
        ax2.set_title(f'Neuron {neuron_idx} High/Low Regions')
        ax2.set_xlabel('Feature 1')
        ax2.set_ylabel('Feature 2')
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/neuron_analysis.png', dpi=150, bbox_inches='tight')
    print("Neuron analysis plot saved!")

def analyze_weight_patterns(model):
    """Analyze what the weights tell us about neuron functions"""
    print("\n=== WEIGHT PATTERN ANALYSIS ===")
    
    layer1_weights = model.layer1.weight.data  # Shape: [hidden_size, input_size]
    layer1_bias = model.layer1.bias.data
    
    for neuron_idx in range(layer1_weights.shape[0]):
        w1, w2 = layer1_weights[neuron_idx, 0], layer1_weights[neuron_idx, 1]
        bias = layer1_bias[neuron_idx]
        
        print(f"\nNeuron {neuron_idx}:")
        print(f"  Weights: [{w1:.3f}, {w2:.3f}], Bias: {bias:.3f}")
        
        # The neuron computes: ReLU(w1*x1 + w2*x2 + bias)
        # It activates when: w1*x1 + w2*x2 + bias > 0
        # This defines a half-plane in input space
        
        if abs(w2) > 1e-6:  # Avoid division by zero
            # Boundary line: w1*x1 + w2*x2 + bias = 0
            # Solving for x2: x2 = -(w1*x1 + bias) / w2
            print(f"  Boundary line: x2 = {-w1/w2:.3f} * x1 + {-bias/w2:.3f}")
            
            # Direction of activation (normal vector)
            norm = torch.sqrt(w1**2 + w2**2)
            print(f"  Activates in direction: [{w1/norm:.3f}, {w2/norm:.3f}]")

def feature_importance_analysis(model, X, y):
    """Simple feature importance using gradients"""
    print("\n=== FEATURE IMPORTANCE ===")
    
    X.requires_grad_(True)
    output = model(X)
    
    # Get gradient of output w.r.t. input
    grad_outputs = torch.ones_like(output)
    gradients = torch.autograd.grad(outputs=output, inputs=X, 
                                  grad_outputs=grad_outputs, 
                                  create_graph=False)[0]
    
    # Average absolute gradients for each feature
    feature_importance = gradients.abs().mean(dim=0)
    
    print(f"Feature 1 importance: {feature_importance[0]:.4f}")
    print(f"Feature 2 importance: {feature_importance[1]:.4f}")
    
    # Clean up
    X.requires_grad_(False)

if __name__ == "__main__":
    print("Loading trained model...")
    
    # Train a fresh model or load if you have one
    model, X, y, _ = train_network()
    
    # Analyze neuron behavior
    analyze_neuron_behavior(model, X, y)
    
    # Visualize what each neuron detects
    visualize_neuron_activations(model, X, y)
    
    # Analyze weight patterns
    analyze_weight_patterns(model)
    
    # Feature importance
    feature_importance_analysis(model, X, y)
    
    print(f"\nVisualization saved to: neuron_analysis.png")
    print("Next: Run 3_circuit_analysis.py to understand how neurons work together!")