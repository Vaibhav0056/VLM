import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):

    def __init__(
        self,
        model_name="distilbert-base-uncased"
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        for param in self.encoder.parameters():
            param.requires_grad = False

        self.encoder.eval()

    def forward(self, input_ids, attention_mask):

        self.encoder.eval()

        with torch.no_grad():
            output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        return output.last_hidden_state

    def mean_pooling(self, embeddings, attention_mask):

        mask = attention_mask.unsqueeze(-1)

        masked_embeddings = embeddings * mask

        summed = masked_embeddings.sum(dim=1)

        counts = mask.sum(dim=1).clamp(min=1)

        return summed / counts