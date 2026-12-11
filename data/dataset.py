import csv

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):

    def __init__(self, csv_path, image_dir):

        self.image_dir = Path(image_dir)

        with open(csv_path, encoding="utf-8") as file:

            self.samples = list(csv.DictReader(file))

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        sample = self.samples[idx]

        image_path = self.image_dir / sample["image"]

        with Image.open(image_path) as img:

            image = img.convert("RGB")

        caption = sample["caption"]

        return image, caption
    
from transformers import (
    ViTImageProcessor,
    AutoTokenizer
)


class CollateFunction:

    def __init__(self):

        self.image_processor = (
            ViTImageProcessor.from_pretrained(
                "google/vit-base-patch16-224"
            )
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased"
        )

    def __call__(self, batch):

        images, captions = zip(*batch)

        # Image preprocessing
        pixel_values = self.image_processor(
            images=list(images),
            return_tensors="pt"
        )["pixel_values"]

        # Text preprocessing
        text_inputs = self.tokenizer(
            list(captions),
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": text_inputs["input_ids"],
            "attention_mask": text_inputs["attention_mask"]
        }