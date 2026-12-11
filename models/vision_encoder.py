import torch
import torch.nn as nn
from models.transformer import TransformerBlock
from transformers import ViTModel

class PatchEmbedding(nn.Module):

    def __init__(self, img_size=224,
                 patch_size=16, embed_dim=768):

        super().__init__()

        self.num_patches = (img_size // patch_size)**2

        self.projection = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embed_dim) * 0.02
        )

        self.pos_embedding = nn.Parameter(
            torch.randn(
                1, self.num_patches + 1, embed_dim
            ) * 0.02
        )

    def forward(self, x):

        B = x.shape[0]

        # Patch projection
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)

        # Add CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Add positional information
        x = x + self.pos_embedding

        return x

class VisionTransformer(nn.Module):

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        embed_dim=768,
        num_heads=12,
        depth=12,
        mlp_ratio=4
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, embed_dim
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim,
                num_heads,
                mlp_ratio
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):

        x = self.patch_embedding(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return x

class PretrainedVisionEncoder(nn.Module):

    def __init__(
        self,
        model_name="google/vit-base-patch16-224"
    ):
        super().__init__()

        self.vit = ViTModel.from_pretrained(model_name)

        # Freeze all parameters
        for param in self.vit.parameters():
            param.requires_grad = False

        self.vit.eval()

    def forward(self, pixel_values):

        self.vit.eval()

        with torch.no_grad():
            output = self.vit(pixel_values=pixel_values)

        return output.last_hidden_state