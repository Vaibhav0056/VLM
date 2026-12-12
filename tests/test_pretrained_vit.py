import torch
from PIL import Image
from transformers import ViTImageProcessor
from models.vision_encoder import PretrainedVisionEncoder

model_name = "google/vit-base-patch16-224"

processor = ViTImageProcessor.from_pretrained(model_name)

model = PretrainedVisionEncoder(model_name)

image = Image.new("RGB", (224, 224), color="steelblue")

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs["pixel_values"]

output = model(pixel_values)

print("Input:", pixel_values.shape)
print("Output:", output.shape)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

assert output.shape == (1, 197, 768)
assert trainable_params == 0
