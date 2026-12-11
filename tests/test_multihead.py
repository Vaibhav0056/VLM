import torch
from models.attention import MultiHeadAttention

model = MultiHeadAttention(
    embed_dim=768,
    num_heads=12
)

x = torch.randn(2, 197, 768)

output = model(x)

print("Input:", x.shape)
print("Output:", output.shape)

assert output.shape == x.shape