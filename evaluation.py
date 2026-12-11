import csv
import argparse
import torch

from pathlib import Path
from tqdm import tqdm

from nltk.translate.bleu_score import (
    corpus_bleu,
    SmoothingFunction
)

from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

from transformers import (
    AutoTokenizer,
    ViTImageProcessor
)

from inference import (
    load_model,
    encode_image,
    generate_caption,
    LLM_NAME,
    VISION_NAME
)


def evaluate(num_samples):

    model = load_model()

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_NAME
    )

    processor = ViTImageProcessor.from_pretrained(
        VISION_NAME
    )

    with open(
        "data/test/captions.csv",
        encoding="utf-8"
    ) as file:

        samples = list(csv.DictReader(file))

    samples = samples[:num_samples]

    if not samples:
        raise ValueError("No test samples found")

    references = []
    predictions = []

    meteor_scores = []
    rouge_scores = []

    results = []

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    for sample in tqdm(samples):

        image_path = (
            Path("data/test/images") /
            sample["image"]
        )

        reference = sample["caption"]

        visual_embeddings = encode_image(
            model,
            processor,
            image_path
        )

        prediction = generate_caption(
            model,
            tokenizer,
            visual_embeddings
        )

        ref_tokens = reference.lower().split()
        pred_tokens = prediction.lower().split()

        references.append([ref_tokens])
        predictions.append(pred_tokens)

        meteor_scores.append(
            meteor_score(
                [ref_tokens],
                pred_tokens
            )
        )

        rouge_scores.append(
            scorer.score(
                reference, prediction
            )["rougeL"].fmeasure
        )

        results.append({
            "image": sample["image"],
            "reference": reference,
            "prediction": prediction
        })

    smooth = SmoothingFunction().method1

    bleu1 = corpus_bleu(
        references,
        predictions,
        weights=(1, 0, 0, 0)
    )

    bleu4 = corpus_bleu(
        references,
        predictions,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smooth
    )

    print("\nEvaluation Results")
    print("Samples:", len(samples))
    print("BLEU-1:", bleu1)
    print("BLEU-4:", bleu4)
    print("METEOR:", sum(meteor_scores) / len(samples))
    print("ROUGE-L:", sum(rouge_scores) / len(samples))

    Path("results").mkdir(exist_ok=True)

    with open(
        "results/evaluation.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "reference",
                "prediction"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("Results saved successfully")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num_samples",
        type=int,
        default=10
    )

    args = parser.parse_args()

    evaluate(args.num_samples)