import torch
import torch.nn as nn

from models.lora import LoRALinear

base = nn.Linear(576, 576)

model = LoRALinear(
    base_layer=base,
    rank=8,
    alpha=16
)

x = torch.randn(2, 32, 576)

output = model(x)

# Initially identical to pretrained layer
assert torch.allclose(output, base(x))

loss = output.square().mean()
loss.backward()

assert model.A.grad is not None
assert model.B.grad is not None
assert base.weight.grad is None

trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Output:", output.shape)
print("Trainable parameters:", trainable)
print("Test passed")