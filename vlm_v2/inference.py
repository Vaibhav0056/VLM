import shutil
import time
from pathlib import Path
from uuid import uuid4

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file

from .cache import open_images
from .checkpoint import read_checkpoint
from .config import ModelConfig
from .io import file_digest, read_json, write_json
from .model import CaptionModel, VisionEncoder, language_model, load_tokenizer, make_qformer
from .train import restore_weights


class Captioner:
    def __init__(self, model, vision, config, device, metadata, load_seconds):
        self.device = torch.device(device)
        self.model = model.to(self.device).requires_grad_(False).eval()
        self.vision = vision.to(self.device).eval()
        self.config = config
        self.metadata = metadata
        self.load_seconds = load_seconds

    @classmethod
    def load(cls, source, device="cpu", architecture=None):
        started = time.perf_counter()
        source = Path(source)
        if (source / "model.json").is_file():
            metadata = read_json(source / "model.json")
            config = ModelConfig.model_validate(metadata["model"])
            if metadata.get("format") != 1 or metadata.get("architecture") != config.architecture:
                raise ValueError("Invalid VLM export metadata")
            if architecture and architecture != config.architecture:
                raise ValueError(f"Expected {architecture}, found {config.architecture}")
            vision = VisionEncoder.load(config.vision, source / "processor")
            qformer = make_qformer(config, vision.width, pretrained=False)
            qformer.load_state_dict(load_file(source / "qformer.safetensors"))
            llm, _ = language_model(config, adapters=False,
                                    merged=source / "language" if metadata["merged"] else None)
            if not metadata["merged"]:
                llm = PeftModel.from_pretrained(llm, source / "adapter")
            tokenizer = load_tokenizer(config.language, source / "tokenizer")
            model = cls.caption_model(qformer, llm, tokenizer, config)
            model.projector.load_state_dict(load_file(source / "projector.safetensors"))
            metadata = metadata["training"] | {"architecture": config.architecture}
        elif source.is_dir() and (source / "qformer.pth").is_file():
            if architecture and architecture != "custom_v1":
                raise ValueError("Historical checkpoint directory contains custom_v1 weights")
            config = ModelConfig(architecture="custom_v1", rank=8, alpha=16,
                                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"])
            vision = VisionEncoder.load(config.vision)
            qformer = make_qformer(config, vision.width, pretrained=False)
            qformer.load_state_dict(torch.load(source / "qformer.pth", weights_only=True,
                                               map_location="cpu")["qformer"])
            llm, _ = language_model(config, adapters=False)
            llm = PeftModel.from_pretrained(llm, source / "lora_adapter")
            model = cls.caption_model(qformer, llm, load_tokenizer(config.language), config)
            projector = torch.load(source / "projector.pth", weights_only=True, map_location="cpu")
            model.projector.load_state_dict(projector["projector"])
            total = sum(parameter.numel() for parameter in model.parameters())
            total += sum(parameter.numel() for parameter in vision.parameters())
            trainable = sum(parameter.numel() for name, parameter in model.llm.named_parameters() if "lora_" in name)
            trainable += sum(parameter.numel() for parameter in model.projector.parameters())
            metadata = {
                "architecture": "custom_v1", "epoch": projector.get("epoch"),
                "best_validation_loss": projector.get("val_loss"),
                "parameters": {"total": total, "trainable": trainable, "trainable_percent": 100 * trainable / total},
            }
        else:
            if architecture and architecture != "reference_v2":
                raise ValueError("Select a V1 legacy checkpoint directory or V1 inference export")
            state = read_checkpoint(source, stage=2)
            metadata = state["metadata"] | {"epoch": state["epoch"], "step": state["step"],
                                           "best_validation_loss": -state["best"] if state["best"] is not None else None}
            config = ModelConfig.model_validate(metadata["config"]["model"])
            vision = VisionEncoder.load(config.vision)
            qformer = make_qformer(config, vision.width, pretrained=False)
            llm, _ = language_model(config)
            model = CaptionModel(qformer, llm, load_tokenizer(config.language), config)
            restore_weights(model, state["weights"], 2)
        instance = cls(model, vision, config, device, metadata, 0)
        instance.sync()
        instance.load_seconds = time.perf_counter() - started
        return instance

    @staticmethod
    def caption_model(qformer, llm, tokenizer, config):
        if config.architecture == "custom_v1":
            from models.projector import MLPProjector
            projector = MLPProjector(768, config.projector_hidden, llm.get_input_embeddings().embedding_dim)
            return CaptionModel(qformer, llm, tokenizer, config, projector=projector)
        return CaptionModel(qformer, llm, tokenizer, config)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def encode(self, images):
        return self.model.visual_prefix(self.vision.encode(images, self.device))

    def captions(self, images, settings):
        return self.model.decode(self.encode(images), settings)[0]

    def files(self, paths, settings, batch_size):
        from .train import batches

        for batch in batches(paths, batch_size):
            images = open_images(Path("."), [{"path": path} for path in batch])
            yield from zip(batch, self.captions(images, settings))


class FirstToken:
    """Hugging Face sends the initial input IDs before sending new tokens."""
    def __init__(self, sync):
        self.sync = sync
        self.initial = True
        self.at = None

    def put(self, value):
        if self.initial:
            self.initial = False
        elif self.at is None and value.numel():
            self.sync()
            self.at = time.perf_counter()

    def end(self):
        pass


def benchmark(captioner, image, settings):
    import psutil

    if captioner.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(captioner.device)
    captioner.sync()
    started = time.perf_counter()
    prefix = captioner.encode([image])
    captioner.sync()
    decoding_started = time.perf_counter()
    streamer = FirstToken(captioner.sync) if settings.num_beams == 1 and settings.use_cache else None
    _, tokens = captioner.model.decode(prefix, settings, streamer=streamer)
    captioner.sync()
    ended = time.perf_counter()
    return {
        "load_seconds": captioner.load_seconds, "encode_seconds": decoding_started - started,
        "first_token_seconds": streamer.at - started if streamer and streamer.at else None,
        "generation_seconds": ended - decoding_started, "total_seconds": ended - started,
        "generated_tokens": tokens.shape[1],
        "tokens_per_second": tokens.shape[1] / (ended - decoding_started),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(captioner.device)
        if captioner.device.type == "cuda" else None,
    }


def export_model(source, destination, *, merge=False, metrics=None, probe=None, device="cpu"):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Inference export already exists: {destination}")
    captioner = Captioner.load(source, device)
    temporary = destination.with_name(f".{destination.name}-{uuid4().hex[:8]}")
    temporary.mkdir(parents=True)
    try:
        model = captioner.model
        config = captioner.config
        for name, module in (("qformer", model.qformer), ("projector", model.projector)):
            save_file({key: value.detach().cpu().contiguous()
                       for key, value in module.state_dict().items()}, temporary / f"{name}.safetensors")
        model.tokens.tokenizer.save_pretrained(temporary / "tokenizer")
        captioner.vision.processor.save_pretrained(temporary / "processor")
        llm = model.llm
        if merge:
            if hasattr(llm, "merge_and_unload"):
                llm = llm.merge_and_unload()
                model.llm = llm
            llm.save_pretrained(temporary / "language", safe_serialization=True)
        elif hasattr(llm, "peft_config"):
            llm.save_pretrained(temporary / "adapter", safe_serialization=True, save_embedding_layers=False)
        else:
            raise ValueError("This source already has merged LoRA weights; export it with --merge")
        write_json(temporary / "model.json", {"format": 1, "architecture": config.architecture,
                                            "model": config.model_dump(), "training": captioner.metadata,
                                            "source_sha256": file_digest(source) if Path(source).is_file() else None,
                                            "merged": merge})
        if metrics and Path(metrics).is_file():
            shutil.copyfile(metrics, temporary / "evaluation.json")
        (temporary / "README.md").write_text(
            f"# {config.architecture}\n\nImage captioning model trained using a frozen ViT and "
            "a visual prefix for a causal language model. See model.json for model revisions and "
            "training metadata. Caption accuracy depends on the training data and image content. "
            "The export requires access to its pinned vision backbone and, for adapter exports, "
            "its pinned base language model.\n", encoding="utf-8")
        from PIL import Image
        from .config import DecodeConfig

        if probe is None:
            image = Image.new("RGB", (32, 32), color=(93, 121, 150))
        else:
            with Image.open(probe) as original:
                image = original.convert("RGB")
        settings = DecodeConfig(max_new_tokens=4)
        expected = captioner.captions([image], settings)
        del captioner, model, llm, module
        exported = Captioner.load(temporary, device, architecture=config.architecture)
        actual = exported.captions([image], settings)
        if actual != expected:
            raise ValueError(f"Export round-trip caption changed: {expected!r} versus {actual!r}")
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination
