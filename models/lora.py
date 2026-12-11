import torch
import torch.nn as nn
import math


class LoRALinear(nn.Module):

    def __init__(self, base_layer, rank=8, alpha=16):
        super().__init__()

        self.base_layer = base_layer
        self.scaling = alpha / rank

        # Freeze pretrained weights
        self.base_layer.requires_grad_(False)

        in_dim = base_layer.in_features
        out_dim = base_layer.out_features

        # Low-rank matrices
        self.A = nn.Parameter(
            torch.empty(rank, in_dim)
        )

        self.B = nn.Parameter(
            torch.zeros(out_dim, rank)
        )

        nn.init.kaiming_uniform_(
            self.A, a=math.sqrt(5)
        )

    def forward(self, x):

        original = self.base_layer(x)

        update = x @ self.A.T @ self.B.T

        return original + self.scaling * update