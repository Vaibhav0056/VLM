import torch
import torch.nn as nn

from models.vision_encoder import PretrainedVisionEncoder
from models.q_former import QFormer
from models.projector import MLPProjector
from models.language_model import LanguageModel


class VLM(nn.Module):

    def __init__(
        self,
        qformer_checkpoint=None,
        use_lora=True
    ):
        super().__init__()

        self.vision_encoder = PretrainedVisionEncoder()

        self.qformer = QFormer()

        # Load Stage 1 trained weights
        if qformer_checkpoint is not None:

            checkpoint = torch.load(
                qformer_checkpoint,
                map_location="cpu",
                weights_only=True
            )

            self.qformer.load_state_dict(
                checkpoint["qformer"]
            )

        # Freeze Q-Former
        self.qformer.requires_grad_(False)

        self.language_model = LanguageModel()

        self.projector = MLPProjector(
            llm_dim=self.language_model.hidden_dim
        )

        if use_lora:
            self.language_model.enable_lora()

    def encode_image(self, pixel_values):

        self.vision_encoder.eval()
        self.qformer.eval()

        with torch.no_grad():

            image_features = self.vision_encoder(
                pixel_values
            )

            queries = self.qformer(image_features)

        # Projector must receive gradients
        return self.projector(queries)

    def forward(
        self,
        pixel_values,
        input_ids,
        attention_mask,
        labels=None
    ):

        visual_embeddings = self.encode_image(
            pixel_values
        )

        return self.language_model(
            visual_embeddings=visual_embeddings,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )