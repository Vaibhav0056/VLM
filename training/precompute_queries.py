import argparse
import torch
from pathlib import Path

from models.q_former import QFormer


@torch.no_grad()
def precompute(split, checkpoint_path):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = torch.load(
        f"data/cache/{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = QFormer().to(device)

    model.load_state_dict(checkpoint["qformer"])

    model.eval()

    all_queries = []

    for features in data["image_features"].split(32):

        features = features.to(device).float()

        queries = model(features)

        all_queries.append(queries.cpu().half())

    queries = torch.cat(all_queries)

    Path("data/cache").mkdir(
        parents=True, exist_ok=True
    )

    torch.save(
        queries,
        f"data/cache/{split}_queries.pt"
    )

    print(split, queries.shape)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--split", default="train")
    parser.add_argument("--checkpoint", required=True)

    args = parser.parse_args()

    precompute(args.split, args.checkpoint)