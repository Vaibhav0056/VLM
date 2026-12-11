import torch
from models.transformer import TransformerBlock

model = TransformerBlock()

x = torch.randn(2, 197, 768)

output = model(x)

print("Input:", x.shape)
print("Output:", output.shape)

assert output.shape == x.shape

# Verify backpropagation
loss = output.square().mean()
loss.backward()

print("Backpropagation successful")