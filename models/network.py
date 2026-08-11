import torch
import torch.nn.functional as F
import torch.nn as nn

from models.selective_ssm import SelectiveSSM

class RMSNorm(nn.Module):
    
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + self.eps) * self.weight
    
class SSMNet(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, d_state=16, d_conv=4, expand=2,
                 dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

        self.layers = nn.ModuleList([
            nn.ModuleList([
                RMSNorm(d_model),
                SelectiveSSM(d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                             dt_min=dt_min, dt_max=dt_max)
            ])
            for _ in range(n_layers)
        ])
        
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        """
        x: (Batch, Length) - Indices
        """
        x = self.embedding(x)

        for norm, layer in self.layers:
            # Pre-Norm architecture with Residual connection
            x = x + layer(norm(x))

        x = self.norm_f(x)
        logits = self.head(x)
        return logits

    def allocate_inference_cache(self, batch_size, device=None, dtype=None):
        """One (h, conv_state) pair per layer, for recurrent decoding."""
        return [
            layer.allocate_inference_cache(batch_size, device, dtype)
            for _, layer in self.layers
        ]

    def step(self, token, caches):
        """Advance one token. Cost is independent of how many came before.

        Args:
            token: (Batch,) integer token indices for this timestep.
            caches: list from allocate_inference_cache().

        Returns:
            logits: (Batch, vocab_size)
            caches: updated list to pass to the next call.
        """
        x = self.embedding(token)  # (B, d_model)

        new_caches = []
        for (norm, layer), (h, conv_state) in zip(self.layers, caches):
            y, cache = layer.step(norm(x), h, conv_state)
            x = x + y
            new_caches.append(cache)

        return self.head(self.norm_f(x)), new_caches