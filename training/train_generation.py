import torch
import argparse

from pathlib import Path
from torch.utils.data import DataLoader

from models.generation_model import GenerationModel

from data.cached_generation import (
    CachedGenerationDataset,
    CachedGenerationCollator
)


def get_loader(split, batch_size, shuffle=False):

    return DataLoader(
        CachedGenerationDataset(split),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=CachedGenerationCollator()
    )


@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    total_loss = 0
    total_tokens = 0

    for batch in loader:

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        output = model(**batch)

        tokens = (batch["labels"] != -100).sum().item()

        total_loss += output.loss.item() * tokens
        total_tokens += tokens

    return total_loss / total_tokens


def train(args):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = GenerationModel().to(device)

    train_loader = get_loader(
        "train", args.batch_size, True
    )

    val_loader = get_loader(
        "validation", args.batch_size
    )

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=1e-4,
        weight_decay=0.01
    )

    use_amp = device == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")

    for epoch in range(args.epochs):

        model.train()

        total_loss = 0
        total_tokens = 0

        for step, batch in enumerate(train_loader):

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=use_amp
            ):

                output = model(**batch)

                loss = output.loss

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                trainable_params, 1.0
            )

            scaler.step(optimizer)
            scaler.update()

            tokens = (
                batch["labels"] != -100
            ).sum().item()

            total_loss += loss.item() * tokens
            total_tokens += tokens

            if (step + 1) % 20 == 0:

                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {step + 1} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = total_loss / total_tokens

        val_loss = validate(
            model, val_loader, device
        )

        print(
            f"Epoch {epoch + 1} | "
            f"Train: {train_loss:.4f} | "
            f"Validation: {val_loss:.4f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save({
                "projector": model.projector.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss
            }, output_dir / "projector.pth")

            model.language_model.llm.save_pretrained(
                output_dir / "lora_adapter"
            )

            print("Best checkpoint saved")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output", default="checkpoints/stage2")

    train(parser.parse_args())