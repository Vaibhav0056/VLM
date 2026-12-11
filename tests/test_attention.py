import torch
from models.vision_encoder import PatchEmbedding
from models.attention import SelfAttention

patch_embedding = PatchEmbedding()
self_attention = SelfAttention()

image = torch.randn(2, 3, 224, 224)

x = patch_embedding(image)
output = self_attention(x)

print("Before attention:", x.shape)
print("After attention:", output.shape)

assert output.shape == (2, 197, 768)