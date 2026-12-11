from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HubModel(Settings):
    id: str
    revision: str = "main"

    def kwargs(self):
        return {"revision": self.revision}


class DatasetConfig(Settings):
    source: str = "jxie/flickr8k"
    revision: str = "56f58c967835f7c508d684f36bd7897cca9d7634"
    subset: str | None = None
    kind: Literal["flickr", "conceptual"] = "flickr"
    train: PositiveInt | None = None
    validation: PositiveInt | None = None
    test: PositiveInt | None = None
    retries: PositiveInt = 3
    max_rows: PositiveInt | None = None
    shuffle_buffer: int = Field(0, ge=0)
    url_column: str = "image_url"
    caption_column: str = "caption"
    splits: dict[str, str] = Field(default_factory=dict)

    @property
    def available_splits(self):
        return ("train", "validation") if self.kind == "conceptual" else ("train", "validation", "test")


class ModelConfig(Settings):
    architecture: Literal["reference_v2", "custom_v1"] = "reference_v2"
    vision: HubModel = HubModel(id="google/vit-base-patch16-224", revision="3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3")
    text: HubModel = HubModel(id="distilbert-base-uncased", revision="12040accade4e8a0f71eabdb258fecc2e7e948be")
    language: HubModel = HubModel(id="HuggingFaceTB/SmolLM-135M-Instruct", revision="b5f4b394abe60fe0e4d666139e57bfce520302a9")
    queries: PositiveInt = 32
    cross_every: PositiveInt = 2
    dropout: float = Field(0.1, ge=0, lt=1)
    cross_dropout: float = Field(0, ge=0, lt=1)
    projector_hidden: PositiveInt = 1024
    rank: PositiveInt = 32
    alpha: PositiveInt = 64
    lora_dropout: float = Field(0.05, ge=0, lt=1)
    lora_targets: Literal["all-linear"] | list[str] = "all-linear"
    prompt: str = Field("Describe this image.\n", min_length=1)
    max_length: int = Field(64, ge=2)
    gradient_checkpointing: bool = False


class Stage(Settings):
    epochs: PositiveInt = 15
    batch: PositiveInt = 16
    accumulation: PositiveInt = 1
    patience: PositiveInt = 3
    clip: PositiveFloat = 1.0
    decay: float = Field(0.01, ge=0)
    warmup: float = Field(0.05, ge=0, lt=1)


class AlignmentConfig(Stage):
    pretrained_lr: PositiveFloat = 5e-5
    new_lr: PositiveFloat = 5e-4
    temperature_lr: PositiveFloat = 5e-4
    similarity: Literal["query_max", "mean"] = "mean"
    mode: Literal["rotate", "multi_positive"] = "rotate"
    chunk: PositiveInt = 32
    learn_temperature: bool = True
    freeze_text_weights: bool = False
    max_text_length: PositiveInt = 64


class CaptionConfig(Stage):
    epochs: PositiveInt = 10
    batch: PositiveInt = 4
    accumulation: PositiveInt = 4
    projector_lr: PositiveFloat = 2e-4
    lora_lr: PositiveFloat = 2e-4
    qformer_lr: PositiveFloat = 2e-5
    freeze_epochs: int = Field(1, ge=0)
    unfreeze: Literal["none", "cross", "all"] = "cross"
    mode: Literal["rotate", "all"] = "all"


class CacheConfig(Settings):
    root: Path = Path("artifacts/cache")
    dtype: Literal["float16", "float32", "bfloat16"] = "float16"
    shard_size: PositiveInt = 32
    batch: PositiveInt = 8
    cache_queries: bool = False


class CheckpointConfig(Settings):
    every: int = Field(200, ge=0)
    keep: PositiveInt = 2


class DecodeConfig(Settings):
    max_new_tokens: PositiveInt = 40
    do_sample: bool = False
    num_beams: PositiveInt = 1
    temperature: PositiveFloat = 0.7
    top_k: int = Field(50, ge=0)
    top_p: float = Field(0.9, gt=0, le=1)
    repetition_penalty: PositiveFloat = 1.0
    use_cache: bool = True


class EvalConfig(Settings):
    limit: PositiveInt | None = None
    batch: PositiveInt = 4
    spice: bool = False
    cider: bool = True
    mean_visual: bool = False
    benchmark_images: int = Field(5, ge=0)


class Config(Settings):
    seed: int = Field(42, ge=0, lt=2**32)
    data_root: Path = Path("artifacts/datasets/flickr8k")
    run_root: Path = Path("artifacts/runs/reference_v2/default")
    results_root: Path = Path("results")
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    tensorboard: bool = False
    wandb: bool = False
    dataset: DatasetConfig = DatasetConfig()
    model: ModelConfig = ModelConfig()
    stage1: AlignmentConfig = AlignmentConfig()
    stage2: CaptionConfig = CaptionConfig()
    cache: CacheConfig = CacheConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    generation: DecodeConfig = DecodeConfig()
    evaluation: EvalConfig = EvalConfig()

    @model_validator(mode="after")
    def validate_cache(self):
        if self.cache.cache_queries and self.stage2.unfreeze != "none":
            raise ValueError("Query caching requires a permanently frozen Stage 2 Q-Former")
        return self


def merge(base, updates):
    result = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def read_profile(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"Circular profile inheritance at {path}")
    settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = settings.pop("extends", None)
    return merge(read_profile(path.parent / parent, (*seen, path)), settings) if parent else settings


def load_config(path, overrides=()):
    values = Config().model_dump()
    values = merge(values, read_profile(path))
    for assignment in overrides:
        key, separator, value = assignment.partition("=")
        if not separator or not key:
            raise ValueError(f"Expected KEY=VALUE, got {assignment!r}")
        parts = key.split(".")
        target = values
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
    return Config.model_validate(values)
