import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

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
                 dt_min=1e-3, dt_max=1e-1, grad_checkpoint=False):
        """
        grad_checkpoint: recompute each block during backward instead of keeping
            its activations. The scan materializes tensors of shape
            (B, L, d_inner*d_state), so a wide model at long context can hold
            several GB per layer; checkpointing trades ~30% extra compute for
            keeping only one layer's activations live at a time. Training only -
            it is a no-op under eval()/no_grad.
        """
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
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

        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()

        for norm, layer in self.layers:
            # Pre-Norm architecture with Residual connection
            if use_ckpt:
                # Only norm(x) is kept; everything inside the block is recomputed
                # in backward. use_reentrant=False is the modern implementation
                # and is the one that composes with custom autograd Functions.
                x = x + checkpoint(layer, norm(x), use_reentrant=False)
            else:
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