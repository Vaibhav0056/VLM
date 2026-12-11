import torch
from transformers import AutoTokenizer

from models.language_model import LanguageModel
from models.projector import MLPProjector


model_name = "HuggingFaceTB/SmolLM-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = LanguageModel()

projector = MLPProjector(
    llm_dim=model.hidden_dim
)

# Simulated Q-Former output
queries = torch.randn(1, 32, 768)

visual_embeddings = projector(queries)

# Tokenize caption
inputs = tokenizer(
    "A dog running on grass.",
    return_tensors="pt"
)

labels = inputs["input_ids"].clone()

labels[inputs["attention_mask"] == 0] = -100

output = model(
    visual_embeddings=visual_embeddings,
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    labels=labels
)

print("Visual embeddings:", visual_embeddings.shape)
print("Logits:", output.logits.shape)
print("Loss:", output.loss.item())

# Verify gradient flow
output.loss.backward()

assert all(
    p.grad is not None
    for p in projector.parameters()
)

assert all(
    p.grad is None
    for p in model.llm.parameters()
)

print("Projector gradients: Available")
print("LLM gradients: None")
print("Test passed")