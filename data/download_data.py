import csv
import argparse

from datasets import load_dataset
from pathlib import Path


def download_data(num_samples=20, split="train"):

    dataset = load_dataset(
        "jxie/flickr8k",
        split=split,
        streaming=True
    )

    data_dir = Path("data") / split
    image_dir = data_dir / "images"

    image_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "captions.csv"

    with open(csv_path, "w", newline="",
              encoding="utf-8") as file:

        writer = csv.writer(file)
        writer.writerow(["image", "caption"])

        for i, sample in enumerate(
            dataset.take(num_samples)
        ):

            filename = f"image_{i}.jpg"

            image = sample["image"].convert("RGB")

            image.save(image_dir / filename)

            caption = sample["caption_0"]

            writer.writerow([filename, caption])

            print(f"Saved {filename}: {caption}")

    print(f"Download complete: {data_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num_samples", type=int, default=20
    )

    parser.add_argument(
        "--split", type=str, default="train",
        choices=["train", "validation", "test"]
    )

    args = parser.parse_args()

    download_data(args.num_samples, args.split)