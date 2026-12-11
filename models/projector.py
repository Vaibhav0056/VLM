import torch
import torch.nn as nn


class MLPProjector(nn.Module):

    def __init__(
        self,
        vision_dim=768,
        hidden_dim=1024,
        llm_dim=576
    ):
        super().__init__()

        self.projector = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim)
        )

    def forward(self, x):

        return self.projector(x)