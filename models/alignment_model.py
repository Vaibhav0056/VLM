import torch
import torch.nn as nn

from models.vision_encoder import PretrainedVisionEncoder
from models.text_encoder import TextEncoder
from models.q_former import QFormer


class AlignmentModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.vision_encoder = PretrainedVisionEncoder()

        self.text_encoder = TextEncoder()

        self.qformer = QFormer()

    def forward(self, pixel_values,
                input_ids, attention_mask):

        # Extract visual features
        image_features = self.vision_encoder(
            pixel_values
        )

        # Compress visual features
        queries = self.qformer(image_features)

        # Pool visual query tokens
        image_embeddings = queries.mean(dim=1)

        # Extract textual features
        text_features = self.text_encoder(
            input_ids, attention_mask
        )

        # Pool text tokens
        text_embeddings = self.text_encoder.mean_pooling(
            text_features, attention_mask
        )

        return image_embeddings, text_embeddings