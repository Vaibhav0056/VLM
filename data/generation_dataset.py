import torch

from transformers import (
    AutoTokenizer,
    ViTImageProcessor
)


class GenerationCollator:

    def __init__(self, max_length=64):

        self.image_processor = (
            ViTImageProcessor.from_pretrained(
                "google/vit-base-patch16-224"
            )
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM-135M-Instruct"
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        self.max_length = max_length

        self.prompt = "Describe this image.\n"

    def __call__(self, batch):

        images, captions = zip(*batch)

        pixel_values = self.image_processor(
            images=list(images),
            return_tensors="pt"
        )["pixel_values"]

        prompt_ids = self.tokenizer.encode(
            self.prompt,
            add_special_tokens=False
        )

        all_ids = []
        all_labels = []

        for caption in captions:

            caption_ids = self.tokenizer.encode(
                caption,
                add_special_tokens=False
            )

            # Reserve space for prompt and EOS
            available = (
                self.max_length - len(prompt_ids) - 1
            )

            caption_ids = caption_ids[:available]

            caption_ids.append(
                self.tokenizer.eos_token_id
            )

            input_ids = prompt_ids + caption_ids

            labels = (
                [-100] * len(prompt_ids)
                + caption_ids
            )

            all_ids.append(input_ids)
            all_labels.append(labels)

        # Dynamic padding
        max_len = max(map(len, all_ids))

        masks = []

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
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(all_ids),
            "attention_mask": torch.tensor(masks),
            "labels": torch.tensor(all_labels)
        }