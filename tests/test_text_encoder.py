import torch
from transformers import AutoTokenizer
from models.text_encoder import TextEncoder

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

model = TextEncoder()

captions = [
    "A dog sitting on grass.",
    "A car driving on a road."
]

inputs = tokenizer(
    captions,
    padding=True,
    truncation=True,
    max_length=64,
    return_tensors="pt"
)

output = model(
    inputs["input_ids"],
    inputs["attention_mask"]
)

pooled = model.mean_pooling(
    output,
    inputs["attention_mask"]
)

print("Token IDs:", inputs["input_ids"].shape)
print("Text embeddings:", output.shape)
print("Pooled embeddings:", pooled.shape)

assert pooled.shape == (2, 768)