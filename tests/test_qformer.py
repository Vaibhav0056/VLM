import torch
from models.q_former import QFormer

model = QFormer()

image_features = torch.randn(2, 197, 768)

output = model(image_features)

print("Input:", image_features.shape)
print("Output:", output.shape)

assert output.shape == (2, 32, 768)

# Verify that query tokens receive gradients
loss = output.square().mean()
loss.backward()

assert model.query_tokens.grad is not None

print("Query gradients:",
      model.query_tokens.grad.shape)

print("Backpropagation successful")

params = sum(p.numel() for p in model.parameters())

print("Parameters:", params)