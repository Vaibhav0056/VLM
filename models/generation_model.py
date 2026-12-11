import torch.nn as nn

from models.projector import MLPProjector
from models.language_model import LanguageModel


class GenerationModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.language_model = LanguageModel()

        self.language_model.enable_lora()

        self.projector = MLPProjector(
            llm_dim=self.language_model.hidden_dim
        )

    def forward(
        self,
        queries,
        input_ids,
        attention_mask,
        labels=None
    ):

        visual_embeddings = self.projector(
            queries.float()
        )

        return self.language_model(
            visual_embeddings=visual_embeddings,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )