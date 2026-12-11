import torch
from models.vision_encoder import VisionTransformer

model = VisionTransformer(
    embed_dim=192,
    num_heads=3,
    depth=2
)

model.eval()

image = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(image)

print("Input:", image.shape)
print("Output:", output.shape)

params = sum(p.numel() for p in model.parameters())

print("Parameters:", params)

assert output.shape == (1, 197, 192)