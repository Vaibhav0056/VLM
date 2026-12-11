
import argparse
import torch

from PIL import Image
from peft import PeftModel
from transformers import AutoTokenizer, ViTImageProcessor

from models.vlm import VLM


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LLM_NAME = "HuggingFaceTB/SmolLM-135M-Instruct"
VISION_NAME = "google/vit-base-patch16-224"

PROMPT = "Describe this image.\n"


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

def load_model():

    print("Loading VLM...")

    model = VLM(
        qformer_checkpoint="checkpoints/qformer.pth",
        use_lora=False
    )

    # Load trained projector
    checkpoint = torch.load(
        "checkpoints/projector.pth",
        map_location="cpu",
        weights_only=True
    )

    model.projector.load_state_dict(
        checkpoint["projector"]
    )

    # Load trained LoRA adapters
    model.language_model.llm = PeftModel.from_pretrained(
        model.language_model.llm,
        "checkpoints/lora_adapter"
    )

    model = model.to(DEVICE)

    model.requires_grad_(False)
    model.eval()

    print("Model loaded successfully")
    print("Device:", DEVICE)
    print("Stage 2 epoch:", checkpoint["epoch"])

    return model


# --------------------------------------------------
# Image preprocessing and encoding
# --------------------------------------------------

@torch.inference_mode()
def encode_image(model, processor, image_path):

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    pixel_values = processor(
        images=image,
        return_tensors="pt"
    )["pixel_values"].to(DEVICE)

    visual_embeddings = model.encode_image(pixel_values)

    return visual_embeddings


# --------------------------------------------------
# Autoregressive caption generation
# --------------------------------------------------

@torch.inference_mode()
def generate_caption(
    model,
    tokenizer,
    visual_embeddings,
    max_new_tokens=40,
    temperature=0.7,
    top_k=5,
    do_sample=False
):

    input_ids = tokenizer(
        PROMPT,
        add_special_tokens=False,
        return_tensors="pt"
    )["input_ids"].to(DEVICE)

    generated_ids = []

    for _ in range(max_new_tokens):

        attention_mask = torch.ones_like(input_ids)

        output = model.language_model(
            visual_embeddings=visual_embeddings,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Get logits for the next token
        logits = output.logits[:, -1, :]

        if do_sample:

            # Temperature scaling
            logits = logits / temperature

            # Top-k sampling
            if top_k > 0:

                k = min(top_k, logits.size(-1))

                values, indices = torch.topk(
                    logits, k=k, dim=-1
                )

                probabilities = torch.softmax(
                    values, dim=-1
                )

                sampled = torch.multinomial(
                    probabilities, num_samples=1
                )

                next_token = indices.gather(-1, sampled)

            else:

                probabilities = torch.softmax(
                    logits, dim=-1
                )

                next_token = torch.multinomial(
                    probabilities, num_samples=1
                )

        else:

            # Greedy decoding
            next_token = logits.argmax(
                dim=-1, keepdim=True
            )

        token_id = next_token.item()

        # Stop at EOS
        if token_id == tokenizer.eos_token_id:
            break

        generated_ids.append(token_id)

        # Append generated token to sequence
        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

    caption = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return caption.strip()


# --------------------------------------------------
# Main inference pipeline
# --------------------------------------------------

def main(args):

    model = load_model()

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_NAME
    )

    processor = ViTImageProcessor.from_pretrained(
        VISION_NAME
    )

    visual_embeddings = encode_image(
        model,
        processor,
        args.image
    )

    caption = generate_caption(
        model=model,
        tokenizer=tokenizer,
        visual_embeddings=visual_embeddings,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=args.sample
    )

    print("\n" + "=" * 60)
    print("Image:", args.image)
    print("Generated caption:", caption)
    print("=" * 60)

    # Optional visual grounding test
    if args.test_grounding:

        zero_embeddings = torch.zeros_like(
            visual_embeddings
        )

        zero_caption = generate_caption(
            model,
            tokenizer,
            zero_embeddings,
            max_new_tokens=args.max_tokens,
            do_sample=False
        )

        actual_caption = generate_caption(
            model,
            tokenizer,
            visual_embeddings,
            max_new_tokens=args.max_tokens,
            do_sample=False
        )

        print("\nVISUAL GROUNDING TEST")
        print("With image:", actual_caption)
        print("Without image information:", zero_caption)

        # Compare with a different image
        if args.other_image:

            other_embeddings = encode_image(
                model,
                processor,
                args.other_image
            )

            other_caption = generate_caption(
                model,
                tokenizer,
                other_embeddings,
                max_new_tokens=args.max_tokens,
                do_sample=False
            )

            print("Different image:", args.other_image)
            print("Different caption:", other_caption)


# --------------------------------------------------
# Command-line arguments
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Vision Language Model Inference"
    )

    parser.add_argument(
        "--image", type=str, default="sample.jpg"
    )

    parser.add_argument(
        "--max_tokens", type=int, default=40
    )

    parser.add_argument(
        "--temperature", type=float, default=0.7
    )

    parser.add_argument(
        "--top_k", type=int, default=5
    )

    parser.add_argument(
        "--sample", action="store_true"
    )

    parser.add_argument(
        "--test_grounding", action="store_true"
    )

    parser.add_argument(
        "--other_image", type=str, default=None
    )

    args = parser.parse_args()

    if args.temperature <= 0:
        parser.error("Temperature must be positive")

    if args.max_tokens <= 0:
        parser.error("max_tokens must be positive")

    if args.top_k < 0:
        parser.error("top_k cannot be negative")

    main(args)
