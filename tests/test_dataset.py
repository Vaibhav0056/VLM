from torch.utils.data import DataLoader

from data.dataset import (
    ImageCaptionDataset,
    CollateFunction
)


dataset = ImageCaptionDataset(
    csv_path="data/train/captions.csv",
    image_dir="data/train/images"
)

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=CollateFunction(),
    num_workers=0,
    drop_last=True
)

print("Dataset size:", len(dataset))
print("Total batches:", len(dataloader))

for batch in dataloader:

    for key, value in batch.items():
        print(key, value.shape)

    assert batch["pixel_values"].shape == (
        4, 3, 224, 224
    )

    assert batch["input_ids"].shape == (
        batch["attention_mask"].shape
    )

    break

print("Test passed")