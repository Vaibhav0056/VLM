import torch
from training.contrastive_loss import ContrastiveLoss

torch.manual_seed(42)

criterion = ContrastiveLoss()

image_embeddings = torch.randn(4, 768)

# Perfectly aligned embeddings
matched = image_embeddings.clone()

# Incorrectly aligned embeddings
mismatched = image_embeddings.roll(1, dims=0)

loss1 = criterion(image_embeddings, matched)

loss2 = criterion(image_embeddings, mismatched)

print("Matched loss:", loss1.item())
print("Mismatched loss:", loss2.item())

assert loss1 < loss2

loss2.backward()

print("Temperature gradient:",
      criterion.logit_scale.grad)

print("Test passed")