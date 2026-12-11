import torch
import torch.nn as nn

from models.attention import MultiHeadAttention


class TransformerBlock(nn.Module):

    def __init__(self, embed_dim=768,
                 num_heads=12, mlp_ratio=4):

        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)

        self.attention = MultiHeadAttention(
            embed_dim, num_heads
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = embed_dim * mlp_ratio

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):

        # Attention + residual connection
        x = x + self.attention(self.norm1(x))

        # FFN + residual connection
        x = x + self.ffn(self.norm2(x))

        return x