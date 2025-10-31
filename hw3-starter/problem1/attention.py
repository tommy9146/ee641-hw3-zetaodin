import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.
    """
    d_k = Q.size(-1)
    # [B, H, Lq, Lk]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # mask: 1=keep, 0=mask
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, V)  # [B, H, Lq, d_k]
    return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # x: [B, L, D] -> [B, H, L, d_k]
        B, L, _ = x.size()
        x = x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        return x

    def combine_heads(self, x):
        # x: [B, H, L, d_k] -> [B, L, D]
        B, H, L, d_k = x.size()
        x = x.transpose(1, 2).contiguous().view(B, L, H * d_k)
        return x

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        Q = self.W_q(query)  # [B, Lq, D]
        K = self.W_k(key)    # [B, Lk, D]
        V = self.W_v(value)  # [B, Lv, D]

        Q = self.split_heads(Q)  # [B, H, Lq, d_k]
        K = self.split_heads(K)  # [B, H, Lk, d_k]
        V = self.split_heads(V)  # [B, H, Lv, d_k]

        # Broadcast mask to [B, H, Lq, Lk]
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            mask = mask.expand(B, self.num_heads, mask.size(-2), mask.size(-1))

        attn_out, attn_w = scaled_dot_product_attention(Q, K, V, mask=mask)
        out = self.combine_heads(attn_out)  # [B, Lq, D]
        out = self.W_o(out)
        return out, attn_w


def create_causal_mask(seq_len, device=None):
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)
