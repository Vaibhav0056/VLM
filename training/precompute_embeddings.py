import argparse
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from models.vision_encoder import PretrainedVisionEncoder
from models.text_encoder import TextEncoder
from data.dataset import ImageCaptionDataset, CollateFunction


@torch.no_grad()
def precompute(split="train"):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    vision_encoder = PretrainedVisionEncoder().to(device)
    text_encoder = TextEncoder().to(device)

    dataset = ImageCaptionDataset(
        csv_path=f"data/{split}/captions.csv",
        image_dir=f"data/{split}/images"
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=CollateFunction()
    )

    all_images = []
    all_texts = []

    for step, batch in enumerate(loader):

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        image_features = vision_encoder(
            batch["pixel_values"]
        )

        text_features = text_encoder(
            batch["input_ids"],
            batch["attention_mask"]
        )

        text_embeddings = text_encoder.mean_pooling(
            text_features,
            batch["attention_mask"]
        )

        all_images.append(image_features.cpu().half())
        all_texts.append(text_embeddings.cpu().half())

        print(f"Processed {step + 1}/{len(loader)}")

    Path("data/cache").mkdir(
        parents=True, exist_ok=True
    )

    torch.save({
        "image_features": torch.cat(all_images),
        "text_embeddings": torch.cat(all_texts)
    }, f"data/cache/{split}.pt")

    print("Embeddings saved successfully")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    precompute(args.split)