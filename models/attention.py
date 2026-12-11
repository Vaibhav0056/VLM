import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, embed_dim=768):
        super().__init__()

        self.embed_dim = embed_dim

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale scores
        scores = scores / math.sqrt(self.embed_dim)

        # Normalize scores
        attention = torch.softmax(scores, dim=-1)

        # Weighted combination of values
        output = attention @ V

        return output

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim=768, num_heads=12):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, N, D = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split into multiple heads
        Q = Q.reshape(B, N, self.num_heads,
                      self.head_dim).transpose(1, 2)

        K = K.reshape(B, N, self.num_heads,
                      self.head_dim).transpose(1, 2)

        V = V.reshape(B, N, self.num_heads,
                      self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        attention = torch.softmax(scores, dim=-1)

        output = attention @ V

        # Combine heads
        output = output.transpose(1, 2)
        output = output.reshape(B, N, D)

        return self.out_proj(output)
class CrossAttention(nn.Module):

    def __init__(self, embed_dim=768, num_heads=12):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, queries, context):

        B, N, D = queries.shape
        _, M, _ = context.shape

        # Q comes from query tokens
        Q = self.query(queries)

        # K and V come from image tokens
        K = self.key(context)
        V = self.value(context)

        # Split into multiple heads
        Q = Q.reshape(
            B, N, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.reshape(
            B, M, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.reshape(
            B, M, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Attention
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        attention = torch.softmax(scores, dim=-1)

        output = attention @ V

        # Combine heads
        output = output.transpose(1, 2)
        output = output.reshape(B, N, D)

        return self.out_proj(output)