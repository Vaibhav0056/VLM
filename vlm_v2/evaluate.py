import csv
import io
import math
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from difflib import SequenceMatcher

import torch
from tqdm.auto import tqdm

from .alignment import AlignmentModel
from .cache import open_images, vision_cache
from .checkpoint import read_checkpoint
from .config import Config
from .data import fingerprint, legacy_test_ids, read_manifest
from .inference import Captioner, benchmark
from .io import atomic_write, read_json, write_json
from .model import VisionEncoder, load_tokenizer, make_qformer
from .runtime import device_for, seed_all
from .train import batches, load_stage1, restore_weights, retrieval


def metric_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def caption_metrics(predictions, references, *, cider=True, spice=False):
    from nltk.tokenize import wordpunct_tokenize
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score.rouge_scorer import RougeScorer

    hypotheses = [wordpunct_tokenize(text.lower()) for text in predictions]
    gold = [[wordpunct_tokenize(text.lower()) for text in texts] for texts in references]
    metrics = {}
    for n in range(1, 5):
        metrics[f"BLEU-{n}"] = corpus_bleu(gold, hypotheses, weights=(1 / n,) * n,
                                           smoothing_function=SmoothingFunction().method1)
    missing = {}
    try:
        metrics["METEOR"] = sum(meteor_score(refs, text) for refs, text in zip(gold, hypotheses)) / len(gold)
    except LookupError:
        metrics["METEOR"] = None
        missing["METEOR"] = "NLTK WordNet unavailable; run python -m nltk.downloader wordnet"
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    metrics["ROUGE-L"] = sum(max(rouge.score(ref, hyp)["rougeL"].fmeasure for ref in refs)
                            for hyp, refs in zip(predictions, references)) / len(predictions)
    if cider:
        try:
            from pycocoevalcap.cider.cider import Cider
            scores, _ = Cider().compute_score(
                {i: [" ".join(text) for text in refs] for i, refs in enumerate(gold)},
                {i: [" ".join(text)] for i, text in enumerate(hypotheses)},
            )
            metrics["CIDEr"] = float(scores)
        except ImportError:
            metrics["CIDEr"] = None
            missing["CIDEr"] = "Install pycocoevalcap"
    if spice:
        try:
            from pycocoevalcap.spice.spice import Spice
            score, _ = Spice().compute_score(dict(enumerate(references)),
                                             {i: [text] for i, text in enumerate(predictions)})
            metrics["SPICE"] = float(score) if math.isfinite(score) else None
            if metrics["SPICE"] is None:
                missing["SPICE"] = "SPICE returned a non-finite corpus score"
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            metrics["SPICE"] = None
            missing["SPICE"] = str(error)
        except Exception as error:
            from subprocess import CalledProcessError
            if not isinstance(error, CalledProcessError):
                raise
            metrics["SPICE"] = None
            missing["SPICE"] = f"SPICE Java evaluation failed: {error}"
    return metrics, missing


def write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda output: output.write(stream.getvalue().encode("utf-8")))


def select_test(cfg, legacy_test=None):
    rows = read_manifest(cfg.data_root, "test")
    if legacy_test:
        ids = legacy_test_ids(legacy_test, rows)
        rows = [row for row in rows if row["id"] in ids]
    return rows[:cfg.evaluation.limit]


def test_retrieval(cfg, stage1="best", legacy=None, rows=None):
    device = device_for(cfg)
    rows = rows if rows is not None else select_test(cfg)
    if legacy is None:
        _, state = load_stage1(cfg, stage1)
        saved_cfg = Config.model_validate(state["metadata"]["config"])
        vision = VisionEncoder.load(cfg.model.vision)
        visual = vision_cache(cfg, "test", vision)
        qformer = make_qformer(cfg.model, vision.width, pretrained=False)
        model = AlignmentModel(qformer, saved_cfg.stage1).to(device)
        restore_weights(model, state["weights"], 1)
        return test_scores(model, rows, visual, cfg, device)

    from models.text_encoder import TextEncoder

    class LegacyAlignment:
        def __init__(self, captioner, encoder):
            self.captioner = captioner
            self.encoder = encoder
            self.settings = cfg.stage1.model_copy(update={"similarity": "mean"})
            self.scale = torch.tensor(1 / 0.07, device=device)
            self.qformer = self

        def eval(self):
            return self

        def encode_image(self, visual):
            return self.captioner.model.qformer(visual)

        def encode_text(self, ids, mask):
            return self.encoder.mean_pooling(self.encoder(ids, mask), mask)

    captioner = legacy if isinstance(legacy, Captioner) else Captioner.load(legacy, device, "custom_v1")
    visual = vision_cache(cfg, "test", captioner.vision)
    model = LegacyAlignment(captioner, TextEncoder(cfg.model.text.id).to(device))
    return test_scores(model, rows, visual, cfg, device)


def test_scores(model, rows, visual, cfg, device):
    scores = retrieval(model, rows, visual, load_tokenizer(cfg.model.text), device, cfg.stage1.batch)
    scores["test_contrastive_loss"] = scores.pop("validation_loss")
    return scores


def shuffle_indices(length, seed):
    if length < 2:
        return None
    order = list(range(length))
    random.Random(seed).shuffle(order)
    shuffled = [0] * length
    for index, image in enumerate(order):
        shuffled[image] = order[(index + 1) % length]
    return torch.tensor(shuffled)


@torch.inference_mode()
def condition(captioner, prefixes, rows, cfg):
    batch_size = cfg.evaluation.batch
    predictions = []
    for start in tqdm(range(0, len(rows), batch_size), desc="Caption generation"):
        prefix = prefixes[start:start + batch_size].to(captioner.device)
        captions, _ = captioner.model.decode(prefix, cfg.generation)
        predictions.extend(captions)
    total_loss = total_tokens = 0
    references = [row["captions"] for row in rows]
    image_batch = max(1, batch_size // max(map(len, references)))
    for start in tqdm(range(0, len(rows), image_batch), desc="Teacher-forced evaluation"):
        prefix = prefixes[start:start + image_batch].to(captioner.device)
        loss, count = captioner.model.reference_loss(prefix, references[start:start + image_batch])
        total_loss += loss.item()
        total_tokens += count
    values, unavailable = caption_metrics(predictions, references, cider=cfg.evaluation.cider, spice=cfg.evaluation.spice)
    return predictions, values | {"teacher_forced_loss": total_loss / total_tokens,
                                  "target_tokens": total_tokens}, unavailable


def evaluate(cfg, source, *, stage1="best", legacy_test=None, grounding=True, run_retrieval=True):
    seed_all(cfg.seed)
    captioner = Captioner.load(source, device_for(cfg))
    rows = select_test(cfg, legacy_test)
    device = captioner.device
    label = "v1" if captioner.config.architecture == "custom_v1" else "v2"
    root = cfg.results_root / label
    conditions = {}
    predictions = {}
    unavailable = {}
    with torch.inference_mode():
        prefixes = torch.cat([captioner.encode(open_images(cfg.data_root, group)).cpu()
                              for group in batches(rows, cfg.evaluation.batch)])
        shuffled = shuffle_indices(len(rows), cfg.seed)
        names = ["correct"]
        if grounding:
            names += ["zero"] + (["shuffled"] if shuffled is not None else [])
            if cfg.evaluation.mean_visual:
                names.append("mean")
        for name in names:
            seed_all(cfg.seed)
            if name == "correct":
                visual = prefixes
            elif name == "zero":
                visual = torch.zeros_like(prefixes)
            elif name == "shuffled":
                visual = prefixes[shuffled]
            else:
                visual = prefixes.mean(0, keepdim=True).expand_as(prefixes)
            captions, values, missing = condition(captioner, visual, rows, cfg)
            predictions[name] = captions
            if name != "correct":
                values["caption_similarity"] = sum(
                    SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
                    for a, b in zip(predictions["correct"], captions)
                ) / len(rows)
            conditions[name] = values
            unavailable.update(missing)
    timing = [benchmark(captioner, image, cfg.generation)
              for image in open_images(cfg.data_root, rows[:cfg.evaluation.benchmark_images])]
    summary = {key: sum(values) / len(values) for key in timing[0]
               if (values := [row[key] for row in timing if row[key] is not None])} if timing else {}
    if cfg.generation.num_beams > 1 or not cfg.generation.use_cache:
        unavailable["first_token_seconds"] = "Token streaming requires cached non-beam decoding"
    if grounding and shuffled is None:
        unavailable["shuffled"] = "At least two distinct image IDs are required"
    result = {
        "model": label, "architecture": captioner.config.architecture, "checkpoint": str(source),
        "device": str(device), "images": len(rows), "total_references": sum(len(row["captions"]) for row in rows),
        "references_per_image": sorted({len(row["captions"]) for row in rows}),
        "manifest_fingerprint": fingerprint(rows), "seed": cfg.seed, "decoding": cfg.generation.model_dump(),
        "prompt": captioner.config.prompt, "max_caption_sequence_length": captioner.config.max_length,
        "caption_protocol": "lowercase WordPunct for BLEU, METEOR and CIDEr; ROUGE-L stemmed best reference",
        "packages": {p: metric_version(p) for p in ("nltk", "rouge-score", "pycocoevalcap", "torch", "transformers")},
        "conditions": conditions, "unavailable": unavailable,
        "latency": summary, "benchmark_images": len(timing),
        "parameters": captioner.metadata.get("parameters", {}),
        "validation_perplexity": (math.exp(min(700, captioner.metadata["best_validation_loss"]))
                                  if captioner.metadata.get("best_validation_loss") is not None else None),
    }
    if run_retrieval:
        result["retrieval"] = test_retrieval(cfg, stage1, captioner if label == "v1" else None, rows=rows)
        result["retrieval_cache_dtype"] = cfg.cache.dtype
    write_json(root / "metrics.json", result)
    import json
    write_csv(root / "predictions.csv", [
        {"image_id": row["id"], "path": row["path"], "references": json.dumps(row["captions"], ensure_ascii=False),
         **{name: captions[index] for name, captions in predictions.items()},
         "shuffled_image_id": rows[shuffled[index].item()]["id"] if "shuffled" in predictions else None}
        for index, row in enumerate(rows)
    ])
    return result


def compare(root):
    root = Path(root)
    v1, v2 = [read_json(root / name / "metrics.json") for name in ("v1", "v2")]
    for key in ("manifest_fingerprint", "decoding", "seed", "caption_protocol",
                "prompt", "max_caption_sequence_length"):
        if v1.get(key) != v2.get(key):
            raise ValueError(f"Evaluation protocols differ in {key}; evaluate both models with the same settings")
    for package in ("nltk", "rouge-score", "pycocoevalcap", "transformers"):
        if v1["packages"].get(package) != v2["packages"].get(package):
            raise ValueError(f"Evaluation library versions differ for {package}")
    rows = []
    for condition_name in v1["conditions"].keys() & v2["conditions"].keys():
        for metric, score in v1["conditions"][condition_name].items():
            score2 = v2["conditions"][condition_name].get(metric)
            rows.append({"condition": condition_name, "metric": metric, "v1": score, "v2": score2})
    for group_name in ("retrieval", "latency"):
        if group_name == "latency" and (v1["device"], v1["benchmark_images"]) != (v2["device"], v2["benchmark_images"]):
            continue
        if group_name == "retrieval" and v1.get("retrieval_cache_dtype") != v2.get("retrieval_cache_dtype"):
            continue
        for metric, score in v1.get(group_name, {}).items():
            if metric in v2.get(group_name, {}):
                rows.append({"condition": group_name, "metric": metric, "v1": score,
                             "v2": v2[group_name][metric]})
    rows.sort(key=lambda row: (row["condition"], row["metric"]))
    write_csv(root / "comparison.csv", rows)
    lines = ["| Condition | Metric | V1 | V2 |", "|---|---|---:|---:|"]
    for row in rows:
        values = [f"{value:.5g}" if value is not None else "Unavailable" for value in (row["v1"], row["v2"])]
        lines.append(f"| {row['condition']} | {row['metric']} | {values[0]} | {values[1]} |")
    atomic_write(root / "comparison.md", lambda stream: stream.write(("\n".join(lines) + "\n").encode()))
    return rows
