import torch
from models.attention import CrossAttention

model = CrossAttention()

queries = torch.randn(2, 32, 768)

image_features = torch.randn(2, 197, 768)

output = model(queries, image_features)

print("Queries:", queries.shape)
print("Image features:", image_features.shape)
print("Output:", output.shape)

assert output.shape == (2, 32, 768)

# Test gradient flow
output.square().mean().backward()

print("Backpropagation successful")