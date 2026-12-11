import torch
import torch.nn as nn

from models.attention import MultiHeadAttention
from models.attention import CrossAttention


class QFormerBlock(nn.Module):

    def __init__(self, embed_dim=768, num_heads=12):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)

        self.self_attention = MultiHeadAttention(
            embed_dim, num_heads
        )

        self.cross_attention = CrossAttention(
            embed_dim, num_heads
        )

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, queries, image_features):

        # Communication between queries
        queries = queries + self.self_attention(
            self.norm1(queries)
        )

        # Extract visual information
        queries = queries + self.cross_attention(
            self.norm2(queries), image_features
        )

        # Refine extracted information
        queries = queries + self.ffn(
            self.norm3(queries)
        )

        return queries
    
class QFormer(nn.Module):

    def __init__(
        self,
        embed_dim=768,
        num_heads=12,
        num_queries=32,
        depth=2
    ):
        super().__init__()

        self.query_tokens = nn.Parameter(
            torch.randn(1, num_queries, embed_dim) * 0.02
        )

        self.blocks = nn.ModuleList([
            QFormerBlock(embed_dim, num_heads)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, image_features):

        B = image_features.shape[0]

        queries = self.query_tokens.expand(B, -1, -1)

        for block in self.blocks:
            queries = block(queries, image_features)

        return self.norm(queries)