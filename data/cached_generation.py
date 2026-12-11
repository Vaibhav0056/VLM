import csv
import torch

from torch.utils.data import Dataset
from transformers import AutoTokenizer


class CachedGenerationDataset(Dataset):

    def __init__(self, split):

        self.queries = torch.load(
            f"data/cache/{split}_queries.pt",
            map_location="cpu",
            weights_only=True
        )

        with open(
            f"data/{split}/captions.csv",
            encoding="utf-8"
        ) as file:

            self.samples = list(csv.DictReader(file))

        assert len(self.queries) == len(self.samples)

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        return (
            self.queries[idx],
            self.samples[idx]["caption"]
        )


class CachedGenerationCollator:

    def __init__(self, max_length=64):

        self.tokenizer = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM-135M-Instruct"
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        self.prompt_ids = self.tokenizer.encode(
            "Describe this image.\n",
            add_special_tokens=False
        )

        self.max_length = max_length

        assert max_length > len(self.prompt_ids) + 1

    def __call__(self, batch):

        queries, captions = zip(*batch)

        all_ids = []
        all_labels = []
        masks = []

        for caption in captions:

            caption_ids = self.tokenizer.encode(
                caption,
                add_special_tokens=False
            )

            available = (
                self.max_length -
                len(self.prompt_ids) - 1
            )

            caption_ids = caption_ids[:available]

            caption_ids.append(
                self.tokenizer.eos_token_id
            )

            ids = self.prompt_ids + caption_ids

            labels = (
                [-100] * len(self.prompt_ids)
                + caption_ids
            )

            all_ids.append(ids)
            all_labels.append(labels)

        max_len = max(map(len, all_ids))

        for i in range(len(all_ids)):

            length = len(all_ids[i])
            padding = max_len - length

            masks.append(
                [1] * length + [0] * padding
            )

            all_ids[i] += (
                [self.tokenizer.pad_token_id] * padding
            )

            all_labels[i] += [-100] * padding

        return {
            "queries": torch.stack(queries),
            "input_ids": torch.tensor(all_ids),
            "attention_mask": torch.tensor(masks),
            "labels": torch.tensor(all_labels)
        }