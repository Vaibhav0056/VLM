import torch

from torch.utils.data import DataLoader

from data.dataset import ImageCaptionDataset
from data.generation_dataset import GenerationCollator
from models.vlm import VLM


dataset = ImageCaptionDataset(
    csv_path="data/train/captions.csv",
    image_dir="data/train/images"
)

loader = DataLoader(
    dataset,
    batch_size=1,
    collate_fn=GenerationCollator()
)

model = VLM(
    qformer_checkpoint=None,
    use_lora=True
)

batch = next(iter(loader))

for key, value in batch.items():
    print(key, value.shape)

output = model(**batch)

print("Logits:", output.logits.shape)
print("Loss:", output.loss.item())

output.loss.backward()

# Verify gradients
assert model.qformer.query_tokens.grad is None

assert all(
    p.grad is not None
    for p in model.projector.parameters()
)

assert any(
    p.grad is not None
    for name, p in model.named_parameters()
    if "lora_" in name
)

print("Q-Former: Frozen")
print("Projector: Gradients available")
print("LoRA: Gradients available")

total = sum(
    p.numel() for p in model.parameters()
)

trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total)
print("Trainable parameters:", trainable)
print("Trainable percentage:", 100 * trainable / total)

print("Test passed")