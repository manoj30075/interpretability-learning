"""
Circuit Analysis - Understanding How Neurons Work Together
This explores the concept of "circuits" - groups of neurons that collaborate
to implement specific algorithms or computations.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from simple_network import SimpleNetwork, generate_data, train_network

def analyze_information_flow(model, X, y):
    """Trace how information flows through the network"""
    print("=== INFORMATION FLOW ANALYSIS ===")
    
    # Get activations at each layer
    activations = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hooks for all layers
    handles = []
    handles.append(model.layer1.register_forward_hook(hook_fn('layer1_pre_activation')))
    handles.append(model.activation.register_forward_hook(hook_fn('layer1_post_activation')))
    handles.append(model.layer2.register_forward_hook(hook_fn('output')))
    
    # Forward pass
    with torch.no_grad():
        final_output = model(X)
    
    # Clean up hooks
    for handle in handles:
        handle.remove()
    
    # Analyze each stage
    print("Information transformation at each layer:")
    print(f"Input shape: {X.shape}")
    print(f"Layer 1 output (pre-ReLU): {activations['layer1_pre_activation'].shape}")
    print(f"Layer 1 output (post-ReLU): {activations['layer1_post_activation'].shape}")
    print(f"Final output: {activations['output'].shape}")
    
    return activations

def neuron_interaction_analysis(model, X):
    """Analyze how neurons in the hidden layer interact"""
    print("\n=== NEURON INTERACTION ANALYSIS ===")
    
    # Get hidden layer activations
    with torch.no_grad():
        hidden_pre = model.layer1(X)  # Before ReLU
        hidden_post = torch.relu(hidden_pre)  # After ReLU
    
    # Correlation analysis between neurons
    hidden_corr = torch.corrcoef(hidden_post.T)
    
    print("Correlation matrix between hidden neurons:")
    print(hidden_corr.numpy())
    
    # Visualize correlations
    plt.figure(figsize=(8, 6))
    plt.imshow(hidden_corr.numpy(), cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(label='Correlation')
    plt.title('Neuron-Neuron Correlations')
    plt.xlabel('Neuron Index')
    plt.ylabel('Neuron Index')
    
    # Add correlation values as text
    for i in range(hidden_corr.shape[0]):
        for j in range(hidden_corr.shape[1]):
            plt.text(j, i, f'{hidden_corr[i, j]:.2f}', 
                    ha='center', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/neuron_correlations.png', dpi=150)
    print("Correlation plot saved!")

def ablation_study(model, X, y):
    """Remove individual neurons to see their contribution"""
    print("\n=== ABLATION STUDY ===")
    
    # Get baseline performance
    with torch.no_grad():
        baseline_output = torch.sigmoid(model(X))
        baseline_accuracy = ((baseline_output > 0.5) == (y > 0.5)).float().mean()
    
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    
    # Test effect of removing each neuron
    n_neurons = model.layer1.weight.shape[0]
    
    for neuron_idx in range(n_neurons):
        # Create modified model with one neuron "ablated" (set to zero)
        model_copy = SimpleNetwork()
        model_copy.load_state_dict(model.state_dict())
        
        # Zero out the neuron's contribution
        with torch.no_grad():
            # Zero the weights going OUT of this neuron
            model_copy.layer2.weight[0, neuron_idx] = 0
        
        # Test performance
        with torch.no_grad():
            ablated_output = torch.sigmoid(model_copy(X))
            ablated_accuracy = ((ablated_output > 0.5) == (y > 0.5)).float().mean()
        
        accuracy_drop = baseline_accuracy - ablated_accuracy
        print(f"Neuron {neuron_idx} ablation: Accuracy = {ablated_accuracy:.4f} "
              f"(drop: {accuracy_drop:.4f})")

def activation_patching(model, X, y):
    """Advanced technique: patch activations to understand causal effects"""
    print("\n=== ACTIVATION PATCHING ===")
    
    # Take two different inputs
    sample1_idx = 0
    sample2_idx = 1
    
    x1 = X[sample1_idx:sample1_idx+1]  # First sample
    x2 = X[sample2_idx:sample2_idx+1]  # Second sample
    
    print(f"Sample 1 input: {x1.squeeze().numpy()}")
    print(f"Sample 2 input: {x2.squeeze().numpy()}")
    
    # Get original outputs
    with torch.no_grad():
        out1_original = torch.sigmoid(model(x1))
        out2_original = torch.sigmoid(model(x2))
    
    print(f"Sample 1 original output: {out1_original.item():.4f}")
    print(f"Sample 2 original output: {out2_original.item():.4f}")
    
    # Now: take hidden activations from sample 1, but patch in some from sample 2
    hidden1 = torch.relu(model.layer1(x1))
    hidden2 = torch.relu(model.layer1(x2))
    
    # Test patching each neuron individually
    for neuron_idx in range(hidden1.shape[1]):
        # Create patched activation: mostly from sample 1, but neuron_idx from sample 2
        patched_hidden = hidden1.clone()
        patched_hidden[0, neuron_idx] = hidden2[0, neuron_idx]
        
        # Get output with patched activations
        with torch.no_grad():
            patched_output = torch.sigmoid(model.layer2(patched_hidden))
        
        effect = patched_output.item() - out1_original.item()
        print(f"Patching neuron {neuron_idx}: Output = {patched_output.item():.4f} "
              f"(change: {effect:+.4f})")

def visualize_decision_boundary_decomposition(model, X, y):
    """Show how each neuron contributes to the final decision boundary"""
    print("\n=== DECISION BOUNDARY DECOMPOSITION ===")
    
    # Create a grid for visualization
    xx, yy = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    
    # Get hidden activations for the grid
    with torch.no_grad():
        hidden_activations = torch.relu(model.layer1(grid))
        final_output = model.layer2(hidden_activations)
    
    n_neurons = hidden_activations.shape[1]
    
    fig, axes = plt.subplots(2, (n_neurons + 1) // 2, figsize=(5 * ((n_neurons + 1) // 2), 10))
    if len(axes.shape) == 1:
        axes = axes.reshape(2, -1)
    
    # Plot each neuron's contribution
    for neuron_idx in range(n_neurons):
        row = neuron_idx // ((n_neurons + 1) // 2)
        col = neuron_idx % ((n_neurons + 1) // 2)
        
        if row < axes.shape[0] and col < axes.shape[1]:
            ax = axes[row, col]
            
            # This neuron's activation pattern
            neuron_activation = hidden_activations[:, neuron_idx].numpy().reshape(xx.shape)
            
            im = ax.contourf(xx, yy, neuron_activation, levels=20, alpha=0.8, cmap='viridis')
            ax.set_title(f'Neuron {neuron_idx} Activation')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            plt.colorbar(im, ax=ax)
            
            # Overlay some data points
            X_np = X.numpy()
            y_np = y.numpy().flatten()
            ax.scatter(X_np[y_np==1, 0], X_np[y_np==1, 1], c='red', s=10, alpha=0.5)
            ax.scatter(X_np[y_np==0, 0], X_np[y_np==0, 1], c='blue', s=10, alpha=0.5)
    
    # Remove unused subplots
    for i in range(n_neurons, axes.size):
        row = i // axes.shape[1]
        col = i % axes.shape[1]
        if row < axes.shape[0] and col < axes.shape[1]:
            fig.delaxes(axes[row, col])
    
    plt.tight_layout()
    plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/neuron_decomposition.png', dpi=150, bbox_inches='tight')
    print("Decomposition plot saved!")

if __name__ == "__main__":
    print("Training model for circuit analysis...")
    model, X, y, _ = train_network()
    
    # Analyze information flow
    activations = analyze_information_flow(model, X, y)
    
    # Study neuron interactions
    neuron_interaction_analysis(model, X)
    
    # Ablation study
    ablation_study(model, X, y)
    
    # Activation patching
    activation_patching(model, X, y)
    
    # Visualize decision boundary decomposition
    visualize_decision_boundary_decomposition(model, X, y)
    
    print("\nCircuit analysis complete!")
    print("Key insights:")
    print("- Neurons work together to solve the XOR problem")
    print("- Each neuron detects a different region/pattern")
    print("- The final layer combines these patterns")
    print("- Ablating neurons shows their individual importance")
    print("\nNext: Run 4_advanced_techniques.py for more sophisticated methods!")