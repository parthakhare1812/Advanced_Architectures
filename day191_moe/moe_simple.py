import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    """A simple Feed-Forward Network"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        return self.net(x)

class MoE(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Create 4 distinct expert networks
        self.experts = nn.ModuleList([Expert(input_dim, hidden_dim) for _ in range(num_experts)])
        
        # The Gating Network (The Router)
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        # x shape: (batch_size, input_dim)
        
        # 1. Router decides weights
        gate_logits = self.gate(x) 
        weights, indices = torch.topk(gate_logits, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        
        # 2. Route inputs to experts
        final_output = torch.zeros_like(x)
        
        # Loop through each sample in batch (simplified for readability)
        for b in range(x.shape[0]):
            for k in range(self.top_k):
                expert_idx = indices[b, k].item()
                weight = weights[b, k]
                
                # Get the chosen expert
                expert_layer = self.experts[expert_idx]
                
                # Process and accumulate weighted sum
                final_output[b] += weight * expert_layer(x[b].unsqueeze(0)).squeeze(0)
                
        return final_output

# Test it
model = MoE(input_dim=32, hidden_dim=64, num_experts=4, top_k=2)
dummy_input = torch.randn(5, 32) # Batch of 5 tokens
output = model(dummy_input)
print(f"MoE Output Shape: {output.shape}") # Should be [5, 32]