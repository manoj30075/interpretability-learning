"""
Simple Neural Network Training - First Principles of Interpretability
This script creates a tiny neural network to learn basic patterns.
We'll use this to understand how weights encode information.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

class SimpleNetwork(nn.Module):
    def __init__(self, input_size=2, hidden_size=4, output_size=1):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

def generate_data(n_samples=1000):
    """Generate simple XOR-like data for classification"""
    X = torch.randn(n_samples, 2)
    # XOR pattern: output 1 if signs are different, 0 if same
    y = ((X[:, 0] > 0) != (X[:, 1] > 0)).float().unsqueeze(1)
    return X, y

def train_network():
    # Create network and data
    model = SimpleNetwork()
    X, y = generate_data()
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Track training
    losses = []
    
    print("Training simple network...")
    for epoch in range(500):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if epoch % 100 == 0:
            accuracy = ((torch.sigmoid(outputs) > 0.5) == (y > 0.5)).float().mean()
            print(f"Epoch {epoch}: Loss = {loss:.4f}, Accuracy = {accuracy:.4f}")
    
    return model, X, y, losses

def inspect_weights(model):
    """First glimpse into interpretability - what do the weights look like?"""
    print("\n=== WEIGHT INSPECTION ===")
    print("Layer 1 weights (input -> hidden):")
    print(model.layer1.weight.data)
    print(f"Shape: {model.layer1.weight.shape}")
    
    print("\nLayer 1 biases:")
    print(model.layer1.bias.data)
    
    print("\nLayer 2 weights (hidden -> output):")
    print(model.layer2.weight.data)
    print(f"Shape: {model.layer2.weight.shape}")
    
    print("\nLayer 2 bias:")
    print(model.layer2.bias.data)

if __name__ == "__main__":
    # Train the network
    model, X, y, losses = train_network()
    
    # Basic interpretability: look at the weights
    inspect_weights(model)
    
    # Plot training loss
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    # Visualize the learned decision boundary
    plt.subplot(1, 2, 2)
    with torch.no_grad():
        xx, yy = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))
        grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
        Z = torch.sigmoid(model(grid)).numpy().reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
    plt.colorbar(label='Output Probability')
    
    # Plot some data points
    X_np = X.numpy()
    y_np = y.numpy().flatten()
    plt.scatter(X_np[y_np==1, 0], X_np[y_np==1, 1], c='red', label='Class 1', alpha=0.6)
    plt.scatter(X_np[y_np==0, 0], X_np[y_np==0, 1], c='blue', label='Class 0', alpha=0.6)
    plt.title('Decision Boundary')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('/Users/manojreddy/Projects/claude_projects/learning/interpretability/simple_network_results.png', dpi=150)
    print("Plot saved to simple_network_results.png")
    
    print(f"\nResults saved to: simple_network_results.png")
    print("\nNext: Run 2_activation_analysis.py to see what neurons are doing!")