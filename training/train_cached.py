import torch
import argparse
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

from models.q_former import QFormer
from training.contrastive_loss import ContrastiveLoss


def get_loader(split, batch_size, shuffle=False):

    data = torch.load(
        f"data/cache/{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    dataset = TensorDataset(
        data["image_features"],
        data["text_embeddings"]
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle
    )


@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    images = []
    texts = []

    for image_features, text_embeddings in loader:

        image_features = image_features.to(device).float()

        image_emb = model(image_features).mean(dim=1)

        images.append(F.normalize(image_emb, dim=-1))
        texts.append(
            F.normalize(
                text_embeddings.to(device).float(),
                dim=-1
            )
        )

    images = torch.cat(images)
    texts = torch.cat(texts)

    similarity = images @ texts.T

    labels = torch.arange(
        len(images), device=device
    )

    i2t = (similarity.argmax(dim=1) == labels)
    t2i = (similarity.argmax(dim=0) == labels)

    return i2t.float().mean().item(), t2i.float().mean().item()


def train(args):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = get_loader(
        "train", args.batch_size, shuffle=True
    )

    val_loader = get_loader(
        "validation", args.batch_size
    )

    model = QFormer().to(device)
    criterion = ContrastiveLoss().to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) +
        list(criterion.parameters()),
        lr=1e-4,
        weight_decay=0.01
    )

    use_amp = device == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    Path(args.output).mkdir(
        parents=True, exist_ok=True
    )

    best_score = -1

    for epoch in range(args.epochs):

        model.train()
        total_loss = 0

        for image_features, text_embeddings in train_loader:

            image_features = image_features.to(device).float()
            text_embeddings = text_embeddings.to(device).float()

            optimizer.zero_grad()

            with torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=use_amp
            ):
                queries = model(image_features)
                image_embeddings = queries.mean(dim=1)

            loss = criterion(
                image_embeddings.float(),
                text_embeddings
            )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        i2t, t2i = validate(
            model, val_loader, device
        )

        print(
            f"Epoch {epoch + 1} | "
            f"Loss: {avg_loss:.4f} | "
            f"I2T R@1: {i2t:.2%} | "
            f"T2I R@1: {t2i:.2%}"
        )

        checkpoint = {
            "qformer": model.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch + 1
        }

        torch.save(
            checkpoint,
            Path(args.output) / "latest.pth"
        )

        score = (i2t + t2i) / 2

        if score > best_score:

            best_score = score

            torch.save(
                checkpoint,
                Path(args.output) / "best.pth"
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", default="checkpoints")

    train(parser.parse_args())