import torch
from models.projector import MLPProjector

model = MLPProjector()

x = torch.randn(2, 32, 768)

output = model(x)

print("Input:", x.shape)
print("Output:", output.shape)

assert output.shape == (2, 32, 576)

output.square().mean().backward()

params = sum(p.numel() for p in model.parameters())

print("Parameters:", params)
print("Backpropagation successful")