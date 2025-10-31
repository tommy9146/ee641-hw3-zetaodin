"""
Positional encoding implementations for length extrapolation analysis.
"""

import torch
import torch.nn as nn
import math


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from 'Attention is All You Need'.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    This encoding can extrapolate to sequence lengths beyond training.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Precompute [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)           # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *                    # [d_model/2]
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)                                  # even
        pe[:, 1::2] = torch.cos(position * div_term)                                  # odd
        self.register_buffer("pe", pe)  # not trainable

    def forward(self, x):
        """
        x: [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        if seq_len <= self.max_len:
            pos = self.pe[:seq_len, :].unsqueeze(0)                                   # [1, L, D]
            return x + pos
        # On-the-fly for very long sequences
        device = x.device
        position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device).float()
                             * (-math.log(10000.0) / self.d_model))
        pe = torch.zeros(seq_len, self.d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return x + pe.unsqueeze(0)


class LearnedPositionalEncoding(nn.Module):
    """
    Learned absolute positional embeddings.

    Each position gets a learnable embedding vector.
    Cannot extrapolate beyond max_len seen during training.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Learnable table of [max_len, d_model]
        self.position_embeddings = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, x):
        """
        x: [batch, seq_len, d_model]
        """
        batch, seq_len, _ = x.size()
        # positions: clamp to [0, max_len-1] for “beyond range” queries
        positions = torch.arange(seq_len, device=x.device)
        positions = torch.clamp(positions, max=self.max_len - 1)
        pos_emb = self.position_embeddings(positions)                                  # [L, D]
        return x + pos_emb.unsqueeze(0)                                                # [1, L, D] + [B,L,D]


class NoPositionalEncoding(nn.Module):
    """
    Baseline: No positional encoding.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model

    def forward(self, x):
        return x


def get_positional_encoding(encoding_type, d_model, max_len=5000):
    encodings = {
        'sinusoidal': SinusoidalPositionalEncoding,
        'learned': LearnedPositionalEncoding,
        'none': NoPositionalEncoding
    }
    if encoding_type not in encodings:
        raise ValueError(f"Unknown encoding type: {encoding_type}")
    return encodings[encoding_type](d_model, max_len)


def visualize_positional_encoding(encoding_module, max_len=128, d_model=128):
    """
    Return only the positional component for visualization.
    """
    dummy_input = torch.zeros(1, max_len, d_model)
    with torch.no_grad():
        encoded = encoding_module(dummy_input)
        encoding = encoded - dummy_input
    return encoding.squeeze(0).numpy()
