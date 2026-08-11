import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        # Slice div_term so odd d_model doesn't shape-mismatch (cos gets floor(d_model/2) slots)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        # Store with an explicit batch axis so the add below can never broadcast
        # the batch dimension against the sequence dimension.
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """x: (Batch, Length, D_model)"""
        return x + self.pe[:, :x.size(1), :]

class TransformerBaseline(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_head=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        # Standard PyTorch Transformer Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_model*4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (Batch, Length)
        x = self.embedding(x)
        x = self.pos_encoder(x)

        out = self.transformer(x)
        return self.head(out)
