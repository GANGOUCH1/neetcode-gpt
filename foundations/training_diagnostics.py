import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        stats = []
        with torch.no_grad():
            for layer in model:
                x = layer(x)
                if isinstance(layer, nn.Linear):
                    # . The activations are stored in x (which is a torch.Tensor), so you call .mean() and .std() directly on x:

# x.mean().item()
                    mean = round(x.mean().item(), 4)
                    std = round(x.std().item(), 4)
                    dead_fraction = round((x<=0).all(dim=0).float().mean().item(), 4)
                  # dead_fraction and appending the dictionary: (x <= 0).all(dim=0) gives you a 1D boolean tensor (e.g., [True, False, True, ...]) showing which neurons are dead across the whole batch. To turn that into a single fraction (float), convert it to floats with .float() and take .mean().item()
                    stats.append({"mean": mean,
                    "std": std,
                    "dead_fraction" : dead_fraction,})
        return stats

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        stats = []
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        model.zero_grad()
        output = model(x)
        loss = nn.MSELoss()(output, y)
        loss.backward()
        for layer in model:
            if isinstance(layer, nn.Linear):
                grad = layer.weight.grad 
                mean = round(grad.mean().item(),4)
                std = round(grad.std().item(), 4)
                norm = round(torch.norm(grad).item(), 4)
                stats.append({"mean": mean, 
                "std": std,
                "norm": norm})
        return stats  

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        for act in activation_stats:
            if act["dead_fraction"]>0.5:
                return "dead_neurons"
        for grad in  gradient_stats:   
            if grad["norm"] > 1000:
                return "exploding_gradients"
            if gradient_stats and gradient_stats[-1]["norm"] < 1e-5:
                return "vanishing_gradients"
           

                    # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
       
        # Check in priority order (see problem description for thresholds)
        for act in activation_stats:
            if act["std"] < 0.1 :
                return "vanishing_gradients"
            if act["std"] > 10.0:
                return "exploding_gradients"
        return "healthy"
            