import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ContrastiveLoss(nn.Module):

    def __init__(self, temperature=0.07):
        super().__init__()

        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1 / temperature))
        )

    def forward(self, image_embeddings, text_embeddings):

        # L2 normalization
        image_embeddings = F.normalize(
            image_embeddings, dim=-1
        )

        text_embeddings = F.normalize(
            text_embeddings, dim=-1
        )

        # Learnable inverse temperature
        scale = self.logit_scale.exp().clamp(max=100)

        # Similarity matrix
        logits = scale * (
            image_embeddings @ text_embeddings.T
        )

        # Ground truth matching pairs
        B = image_embeddings.shape[0]

        labels = torch.arange(
            B, device=logits.device
        )

        # Bidirectional cross-entropy
        loss_i2t = F.cross_entropy(logits, labels)

        loss_t2i = F.cross_entropy(logits.T, labels)

        return (loss_i2t + loss_t2i) / 2