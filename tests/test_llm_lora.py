import torch

from models.language_model import LanguageModel

model = LanguageModel()

model.enable_lora()

trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

total = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total)
print("Trainable parameters:", trainable)
print("Percentage:", 100 * trainable / total)

assert trainable > 0
assert trainable < total

assert all(
    "lora_" in name
    for name, p in model.named_parameters()
    if p.requires_grad
)