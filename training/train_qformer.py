import torch
from torch.utils.data import DataLoader
from pathlib import Path

from models.alignment_model import AlignmentModel
from training.contrastive_loss import ContrastiveLoss
from data.dataset import (
    ImageCaptionDataset,
    CollateFunction
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 1e-4


def train():

    dataset = ImageCaptionDataset(
        csv_path="data/train/captions.csv",
        image_dir="data/train/images"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=CollateFunction(),
        drop_last=True
    )

    model = AlignmentModel().to(DEVICE)

    criterion = ContrastiveLoss().to(DEVICE)

    optimizer = torch.optim.AdamW(
        list(model.qformer.parameters()) +
        list(criterion.parameters()),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    print("Training device:", DEVICE)

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for step, batch in enumerate(dataloader):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            image_emb, text_emb = model(**batch)

            loss = criterion(image_emb, text_emb)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            print(
                f"Epoch {epoch + 1} | "
                f"Step {step + 1} | "
                f"Loss: {loss.item():.4f}"
            )

        avg_loss = total_loss / len(dataloader)

        print(
            f"Epoch {epoch + 1} complete | "
            f"Average loss: {avg_loss:.4f}"
        )

    Path("checkpoints").mkdir(exist_ok=True)

    torch.save({
        "qformer": model.qformer.state_dict(),
        "criterion": criterion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": EPOCHS
    }, "checkpoints/qformer_stage1.pth")

    print("Checkpoint saved")


if __name__ == "__main__":
    train()