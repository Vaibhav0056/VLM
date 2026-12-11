import json
import pickle
from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm

from .data import fingerprint, read_manifest
from .io import digest, read_json, save_torch, write_json


class FeatureCache:
    def __init__(self, root, split, kind, records, identity, shard_size, dtype):
        self.ids = sorted(record["id"] for record in records)
        self.dtype = getattr(torch, dtype)
        self.metadata = json.loads(json.dumps({
            "format": 1, "split": split, "kind": kind, "fingerprint": fingerprint(records),
            "ids": self.ids, "identity": identity, "shard_size": shard_size, "dtype": dtype,
        }))
        self.path = Path(root) / split / kind / digest(self.metadata)[:24]
        self.shard_size = shard_size
        self.shards = [self.ids[index:index + shard_size] for index in range(0, len(self.ids), shard_size)]
        self.locations = {image_id: divmod(index, shard_size) for index, image_id in enumerate(self.ids)}
        self.memory = OrderedDict()
        self.shape = None

    def shard_path(self, index):
        return self.path / f"{index:05d}.pt"

    def read_shard(self, index):
        data = torch.load(self.shard_path(index), map_location="cpu", weights_only=True)
        values = data["features"]
        if (data["ids"] != self.shards[index] or values.dtype != self.dtype
                or len(values) != len(data["ids"]) or data["metadata"] != self.path.name
                or (self.shape is not None and list(values.shape[1:]) != self.shape)):
            raise ValueError(f"Invalid feature shard {self.shard_path(index)}")
        return values

    def load(self):
        saved = read_json(self.path / "index.json")
        if {key: saved[key] for key in self.metadata} != self.metadata:
            raise ValueError(f"Cache metadata mismatch at {self.path}")
        self.shape = saved["shape"]
        if not all(self.shard_path(index).is_file() for index in range(len(self.shards))):
            raise ValueError(f"Incomplete cache {self.path}; rerun cache preparation")
        return self

    def verify(self):
        self.load()
        for index in range(len(self.shards)):
            self.read_shard(index)
        return {**self.metadata, "shape": self.shape}

    def build(self, records, batch_size, encode):
        by_id = {record["id"]: record for record in records}
        for index, ids in enumerate(tqdm(self.shards, desc=f"Caching {self.metadata['kind']} {self.metadata['split']}")):
            try:
                values = self.read_shard(index)
            except (OSError, ValueError, RuntimeError, EOFError, KeyError, pickle.UnpicklingError):
                batches = [encode([by_id[image_id] for image_id in ids[start:start + batch_size]])
                           .detach().to(device="cpu", dtype=self.dtype)
                           for start in range(0, len(ids), batch_size)]
                values = torch.cat(batches)
                save_torch(self.shard_path(index), {"ids": ids, "features": values, "metadata": self.path.name})
            shape = list(values.shape[1:])
            if self.shape is not None and shape != self.shape:
                raise ValueError("Feature shapes changed within a split")
            self.shape = shape
        write_json(self.path / "index.json", {**self.metadata, "shape": self.shape})
        return self

    def get(self, image_id):
        shard_number, row = self.locations[image_id]
        if shard_number not in self.memory:
            self.memory[shard_number] = self.read_shard(shard_number)
        self.memory.move_to_end(shard_number)
        if len(self.memory) > 32:
            self.memory.popitem(last=False)
        return self.memory[shard_number][row]


def open_images(root, records):
    root = Path(root)
    images = []
    for record in records:
        with Image.open(root / record["path"]) as image:
            images.append(image.convert("RGB"))
    return images


def vision_cache(cfg, split, vision, *, build=False, device="cpu"):
    records = read_manifest(cfg.data_root, split)
    identity = {"model": cfg.model.vision.model_dump(), "preprocessing": vision.processor.to_dict(),
                "resolved_revision": getattr(vision.model.config, "_commit_hash", None),
                "output": "last_hidden_state_with_cls"}
    cache = FeatureCache(cfg.cache.root, split, "vision", records, identity, cfg.cache.shard_size, cfg.cache.dtype)
    if build:
        return cache.build(records, cfg.cache.batch, lambda rows: vision.encode(open_images(cfg.data_root, rows), device))
    return cache.load()


def query_cache(cfg, split, qformer, visual, source_hash, device):
    if any(parameter.requires_grad for parameter in qformer.parameters()):
        raise ValueError("Only a fully frozen Q-Former can be cached")
    records = read_manifest(cfg.data_root, split)
    identity = {"stage1_sha256": source_hash, "vision_cache": visual.path.name,
                "model": cfg.model.model_dump(), "output": "image_queries"}
    cache = FeatureCache(cfg.cache.root, split, "queries", records, identity, cfg.cache.shard_size, cfg.cache.dtype)

    @torch.no_grad()
    def encode(rows):
        batch = torch.stack([visual.get(record["id"]) for record in rows]).to(device, torch.float32)
        return qformer.eval().encode_image(batch)

    return cache.build(records, cfg.cache.batch, encode)


def text_cache(cfg, split, qformer, tokenizer, device):
    if any(parameter.requires_grad for parameter in qformer.backbone.parameters()):
        raise ValueError("Only frozen text features can be cached")
    records = read_manifest(cfg.data_root, split)
    pairs = [dict(record, id=f"{record['id']}:{index}", captions=[caption])
             for record in records for index, caption in enumerate(record["captions"])]
    identity = {"model": cfg.model.text.model_dump(), "tokenizer": str(type(tokenizer).__name__),
                "resolved_revision": getattr(qformer.backbone.config, "_commit_hash", None),
                "max_length": cfg.stage1.max_text_length, "pool": "cls"}
    cache = FeatureCache(cfg.cache.root, split, "text", pairs, identity, cfg.cache.shard_size, cfg.cache.dtype)

    @torch.no_grad()
    def encode(rows):
        tokens = tokenizer([record["captions"][0] for record in rows], max_length=cfg.stage1.max_text_length,
                           padding=True, truncation=True, return_tensors="pt").to(device)
        return qformer.backbone.eval()(input_ids=tokens.input_ids,
                                      attention_mask=tokens.attention_mask).last_hidden_state[:, 0]

    return cache.build(pairs, cfg.cache.batch, encode)
