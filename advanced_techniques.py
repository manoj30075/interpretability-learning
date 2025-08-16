"""
Advanced Interpretability Techniques
This script introduces more sophisticated interpretability methods used
in modern research, adapted for our simple network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from simple_network import SimpleNetwork, generate_data, train_network

class GradCAM:
    """Gradient-weighted Class Activation Mapping for our simple network"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def generate_cam(self, input_tensor, class_idx=None):
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, 0] if output.shape[1] == 1 else output[0, class_idx]
        class_loss.backward()
        
        # Generate CAM
        gradients = self.gradients
        activations = self.activations
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=0)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:])
        for i, w in enumerate(weights):
            cam += w * activations[0, i]
        
        return F.relu(cam)

def integrated_gradients(model, input_tensor, baseline=None, steps=50):
    """Compute integrated gradients for feature attribution"""
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
    
    # Generate interpolated inputs
    alphas = torch.linspace(0, 1, steps).unsqueeze(-1)
    interpolated_inputs = baseline + alphas * (input_tensor - baseline)
    
    # Compute gradients for each interpolated input
    gradients = []
    for interpolated_input in interpolated_inputs:
        interpolated_input.requires_grad_(True)
        output = model(interpolated_input.unsqueeze(0))
        gradient = torch.autograd.grad(outputs=output, inputs=interpolated_input,
                                     grad_outputs=torch.ones_like(output))[0]
        gradients.append(gradient)
    
    # Average gradients and multiply by input difference
    avg_gradients = torch.stack(gradients).mean(dim=0)
    integrated_grads = (input_tensor - baseline) * avg_gradients
    
    return integrated_grads

def feature_visualization(model, neuron_idx, input_size=(2,), lr=0.1, steps=1000):
    """Generate input that maximally activates a specific neuron"""
    # Initialize random input
    input_tensor = torch.randn(1, *input_size, requires_grad=True)
    optimizer = torch.optim.Adam([input_tensor], lr=lr)
    
    activations = []
    
    for step in range(steps):
        optimizer.zero_grad()
        
        # Forward pass to get hidden layer activations
        hidden = torch.relu(model.layer1(input_tensor))
        
        # We want to maximize the activation of neuron_idx
        target_activation = hidden[0, neuron_idx]
        
        # Add regularization to keep input reasonable
        reg_loss = 0.01 * torch.norm(input_tensor)
        loss = -target_activation + reg_loss
        
        loss.backward()
        optimizer.step()
        
        activations.append(target_activation.item())
        
        if step % 200 == 0:
            print(f"Step {step}: Activation = {target_activation.item():.4f}, "
                  f"Input = [{input_tensor[0,0].item():.3f}, {input_tensor[0,1].item():.3f}]")
    
    return input_tensor.detach(), activations

def concept_bottleneck_analysis(model, X, y):
    """Simple concept analysis - what high-level concepts do neurons encode?"""
    print("\n=== CONCEPT BOTTLENECK ANALYSIS ===")
    
    # Get hidden activations
    with torch.no_grad():
        hidden_activations = torch.relu(model.layer1(X))
    
    # Define some simple concepts based on input features
    concepts = {
        'positive_x1': X[:, 0] > 0,
        'positive_x2': X[:, 1] > 0,
        'large_magnitude': torch.norm(X, dim=1) > 1,
        'first_quadrant': (X[:, 0] > 0) & (X[:, 1] > 0),
        'opposite_signs': (X[:, 0] > 0) != (X[:, 1] > 0)
    }
    
    # Analyze correlation between neuron activations and concepts
    print("Neuron-Concept Correlations:")
    for neuron_idx in range(hidden_activations.shape[1]):
        neuron_acts = hidden_activations[:, neuron_idx]
        print(f"\nNeuron {neuron_idx}:")
        
        for concept_name, concept_mask in concepts.items():
            concept_float = concept_mask.float()
            correlation = torch.corrcoef(torch.stack([neuron_acts, concept_float]))[0, 1]
            print(f"  {concept_name}: {correlation:.3f}")

def representational_similarity_analysis(model, X_samples):
    """Analyze how similar different inputs look in the hidden representation"""
    print("\n=== REPRESENTATIONAL SIMILARITY ANALYSIS ===")
    
    # Get hidden representations for sample inputs
    with torch.no_grad():
        hidden_reps = torch.relu(model.layer1(X_samples))
    
    # Compute pairwise similarities (cosine similarity)
    normalized_reps = F.normalize(hidden_reps, p=2, dim=1)
    similarity_matrix = torch.mm(normalized_reps, normalized_reps.t())
    
    print("Representational similarity matrix (first 10 samples):")
    print(similarity_matrix[:10, :10].numpy())
    
    # Visualize with PCA
    if hidden_reps.shape[1] > 2:
        pca = PCA(n_components=2)
        hidden_2d = pca.fit_transform(hidden_reps.numpy())
        
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(similarity_matrix.numpy(), cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Representational Similarity Matrix')
        plt.colorbar()
        
        plt.subplot(1, 2, 2)
        plt.scatter(hidden_2d[:, 0], hidden_2d[:, 1], alpha=0.6)
        plt.title('Hidden Representations (PCA)')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        
        plt.tight_layout()
        plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/representation_analysis.png', dpi=150)
        plt.show()

def probing_analysis(model, X, y):
    """Train linear probes to see what information is linearly accessible"""
    print("\n=== PROBING ANALYSIS ===")
    
    # Get hidden representations
    with torch.no_grad():
        hidden_reps = torch.relu(model.layer1(X))
    
    # Train a linear probe to predict the original labels
    probe = nn.Linear(hidden_reps.shape[1], 1)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
    
    # Training loop
    for epoch in range(100):
        optimizer.zero_grad()
        probe_output = probe(hidden_reps)
        loss = criterion(probe_output, y)
        loss.backward()
        optimizer.step()
    
    # Test probe accuracy
    with torch.no_grad():
        probe_pred = torch.sigmoid(probe(hidden_reps))
        probe_accuracy = ((probe_pred > 0.5) == (y > 0.5)).float().mean()
    
    print(f"Linear probe accuracy: {probe_accuracy:.4f}")
    print("This tells us how much task-relevant information is linearly accessible")
    
    # Analyze probe weights
    print(f"Probe weights: {probe.weight.data.squeeze()}")
    print("These weights tell us which neurons are most important for the task")

def attention_analysis(model, X):
    """Simulate attention-like analysis for our simple network"""
    print("\n=== ATTENTION-LIKE ANALYSIS ===")
    
    # For each neuron, compute how much it "attends" to each input feature
    with torch.no_grad():
        # Get pre-activation values
        pre_activation = model.layer1(X)
        
        # Compute gradients of each neuron w.r.t. input features
        attention_weights = torch.zeros(model.layer1.weight.shape[0], X.shape[1])
        
        for neuron_idx in range(model.layer1.weight.shape[0]):
            # The "attention" is just the weight magnitude for this simple case
            attention_weights[neuron_idx] = model.layer1.weight[neuron_idx].abs()
    
    print("Attention weights (how much each neuron attends to each input feature):")
    print(attention_weights.numpy())
    
    # Visualize attention
    plt.figure(figsize=(8, 6))
    plt.imshow(attention_weights.numpy(), cmap='viridis', aspect='auto')
    plt.title('Neuron Attention to Input Features')
    plt.xlabel('Input Feature')
    plt.ylabel('Neuron')
    plt.colorbar(label='Attention Weight')
    
    for i in range(attention_weights.shape[0]):
        for j in range(attention_weights.shape[1]):
            plt.text(j, i, f'{attention_weights[i, j]:.2f}', 
                    ha='center', va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/attention_analysis.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    print("Running advanced interpretability techniques...")
    
    # Train model
    model, X, y, _ = train_network()
    
    # 1. Integrated Gradients
    print("\n=== INTEGRATED GRADIENTS ===")
    sample_input = X[0]
    ig_attributions = integrated_gradients(model, sample_input)
    print(f"Sample input: {sample_input.numpy()}")
    print(f"Integrated gradients attribution: {ig_attributions.numpy()}")
    
    # 2. Feature Visualization
    print("\n=== FEATURE VISUALIZATION ===")
    for neuron_idx in range(model.layer1.weight.shape[0]):
        optimal_input, activations = feature_visualization(model, neuron_idx, steps=500)
        print(f"\nNeuron {neuron_idx} optimal input: {optimal_input.squeeze().numpy()}")
    
    # 3. Concept Bottleneck Analysis
    concept_bottleneck_analysis(model, X, y)
    
    # 4. Representational Similarity Analysis
    representational_similarity_analysis(model, X[:50])  # Use first 50 samples
    
    # 5. Probing Analysis
    probing_analysis(model, X, y)
    
    # 6. Attention Analysis
    attention_analysis(model, X)
    
    print("\n" + "="*50)
    print("ADVANCED INTERPRETABILITY COMPLETE!")
    print("="*50)
    print("\nKey takeaways:")
    print("- Integrated gradients show feature importance")
    print("- Feature visualization reveals optimal inputs")
    print("- Concept analysis links neurons to interpretable concepts")
    print("- Probing shows what information is linearly accessible")
    print("- These techniques scale to larger, more complex models")
    print("\nYou now have the foundation for modern interpretability research!")