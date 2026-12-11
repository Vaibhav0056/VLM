import torch
from models.vision_encoder import PatchEmbedding

model = PatchEmbedding()

image = torch.randn(2, 3, 224, 224)

output = model(image)

print(output.shape)

assert output.shape == (2, 197, 768)